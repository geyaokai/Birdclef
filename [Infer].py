import os
import gc
import librosa
import numpy as np
import pandas as pd
import openvino.runtime as ov
import cv2
from tqdm.auto import tqdm
import soundfile as sf  # Using soundfile might be more robust for ogg
import shutil  # Import shutil for file copying

print(f"OpenVINO version: {ov.__version__}")


# --- Configuration ---
class CFG_Inference:
    # Paths
    MODEL_BASE_DIR = "/kaggle/input/efficentbo-fold0-4/onnx/default/1/openvino_models"  # Base dir for OpenVINO models
    TEST_AUDIO_DIR = "/kaggle/input/birdclef-2025/test_soundscapes/"  # Adjust if different in submission env
    TAXONOMY_PATH = "/kaggle/input/birdclef-2025/taxonomy.csv"
    SAMPLE_SUB_PATH = (
        "/kaggle/input/birdclef-2025/sample_submission.csv"  # To get column order
    )
    OUTPUT_SUB_PATH = "submission.csv"  # Output file name

    # Model/Data Constants (Should match preprocessing/training)
    MODEL_NAME = "efficientnet_b0"  # Used to find model files
    SR = 32000  # 采样率 (Hz)
    DURATION_SECS = 10  # Model was trained on 10-second inputs
    WINDOW_SHIFT_SECS = 5  # Test prediction window shift
    
    """
    FFT窗口大小，值越大，频率分辨率越高，时间分辨率越低
    增大: 尝试 2048。这可能会更好地捕捉鸟鸣的谐波结构或区分频率相近的鸟鸣，但可能会模糊非常快速的叫声片段。
    减小: 尝试 512。可以提高时间分辨率，捕捉快速变化的叫声，但频率分辨率会降低。
    """
    N_FFT = 1024  # FFT窗口大小，值越大，频率分辨率越高，时间分辨率越低

    HOP_LENGTH = 512  # 帧移（相邻 FFT 窗口之间的样本数），影响时间分辨率
    N_MELS = 128  # 梅尔滤波器的数量，决定频谱图的高度（频率轴维度）
    FMIN = 50  # 计算梅尔频谱时的最低频率 (Hz)
    FMAX = 14000  # 计算梅尔频谱时的最高频率 (Hz)
    TARGET_SHAPE = (256, 256)  # Model input shape (H, W)
    NUM_FOLDS = 5  # 训练时使用的折叠数

    # --- Fold Selection ---
    use_specific_folds = False  # <<< Set to True to use only selected_folds
    selected_folds = [
        0,
        1,
        2,
        3,
        4,
    ]  # <<< List of folds to use if use_specific_folds=True (e.g., [0, 2, 4])

    # Inference settings
    OV_DEVICE = "CPU"  # Or "GPU" if available and configured
    use_tta = True  # <<< Set to True to enable TTA, False to disable
    tta_count = 3  # <<< Number of TTA variations (0: original, 1: h-flip, 2: v-flip)


# --- Helper Functions ---


def load_audio(file_path, sr=CFG_Inference.SR):
    """Loads an audio file."""
    try:
        # Using soundfile for potentially better ogg handling
        audio_data, R = sf.read(file_path)
        # If stereo, convert to mono by averaging channels
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)
        # Resample if sample rate differs
        if R != sr:
            audio_data = librosa.resample(y=audio_data, orig_sr=R, target_sr=sr)
        return audio_data
    except Exception as e:
        print(f"Error loading audio {file_path}: {e}")
        return None


def audio_to_melspec(audio_chunk, cfg):
    """Converts a 10-second audio chunk to a Mel spectrogram matching training."""
    # Ensure audio chunk is exactly 10 seconds long
    target_len = cfg.DURATION_SECS * cfg.SR
    current_len = len(audio_chunk)
    if current_len < target_len:
        # Pad if shorter (using reflection padding)
        pad_width = target_len - current_len
        audio_chunk = np.pad(audio_chunk, (0, pad_width), mode="reflect")
    elif current_len > target_len:
        # Truncate if longer
        audio_chunk = audio_chunk[:target_len]

    # Generate Mel spectrogram (matching training)
    mel_spec = librosa.feature.melspectrogram(
        y=audio_chunk,
        sr=cfg.SR,
        n_fft=cfg.N_FFT,
        hop_length=cfg.HOP_LENGTH,
        n_mels=cfg.N_MELS,
        fmin=cfg.FMIN,
        fmax=cfg.FMAX,
        power=2.0,
    )
    # Convert to dB and normalize (matching training)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    if np.isnan(mel_spec_db).any():  # Handle potential NaNs
        mel_spec_db = np.nan_to_num(
            mel_spec_db, nan=np.min(mel_spec_db)
        )  # Replace NaN with min value

    img_min = mel_spec_db.min()
    img_max = mel_spec_db.max()
    if img_max - img_min < 1e-8:  # Avoid division by zero if max == min
        mel_spec_norm = np.zeros_like(mel_spec_db)
    else:
        mel_spec_norm = (mel_spec_db - img_min) / (img_max - img_min + 1e-8)

    # Resize (matching training)
    if mel_spec_norm.shape != cfg.TARGET_SHAPE:
        mel_spec_norm = cv2.resize(
            mel_spec_norm, cfg.TARGET_SHAPE, interpolation=cv2.INTER_LINEAR
        )

    return mel_spec_norm


def get_centered_audio_chunk(full_audio, target_end_time_secs, window_secs, sr):
    """Extracts a window_secs audio chunk centered around the end of a target 5s window."""
    target_end_sample = target_end_time_secs * sr
    target_center_sample = (
        target_end_sample - (CFG_Inference.WINDOW_SHIFT_SECS / 2) * sr
    )

    half_window_samples = (window_secs / 2) * sr
    start_sample = int(target_center_sample - half_window_samples)
    end_sample = int(target_center_sample + half_window_samples)

    # --- Padding ---
    audio_len = len(full_audio)
    pad_left = 0
    pad_right = 0

    if start_sample < 0:
        pad_left = abs(start_sample)
        start_sample = 0
    if end_sample > audio_len:
        pad_right = end_sample - audio_len
        end_sample = audio_len

    chunk = full_audio[start_sample:end_sample]

    # Apply padding if needed (using reflection padding)
    if pad_left > 0 or pad_right > 0:
        chunk = np.pad(chunk, (pad_left, pad_right), mode="reflect")

    return chunk


# --- NEW: TTA Function ---
def apply_tta(spec, tta_idx):
    """
    Apply test-time augmentation (TTA) to the spectrogram.
    :param spec: Input mel spectrogram (H, W).
    :param tta_idx: Index indicating which TTA to apply (0=None, 1=H-flip, 2=V-flip).
    :return: Augmented spectrogram.
    """
    if tta_idx == 0:
        # No augmentation.
        return spec
    elif tta_idx == 1:
        # Time shift (horizontal flip).
        return np.flip(spec, axis=1).copy()  # Use .copy() to avoid modifying original
    elif tta_idx == 2:
        # Frequency shift (vertical flip).
        return np.flip(spec, axis=0).copy()  # Use .copy() to avoid modifying original
    else:
        # Default: No augmentation
        return spec


# --- Main Inference Logic ---

print("Starting inference process...")
cfg = CFG_Inference()
all_predictions = []  # Initialize prediction list
submission_df = pd.DataFrame()  # Initialize submission DataFrame

# 1. Load Metadata (Load taxonomy first to get species list)
print("Loading metadata...")
species_list = []
try:
    taxonomy_df = pd.read_csv(cfg.TAXONOMY_PATH)
    # --- Ensure species IDs are strings ---
    species_list = taxonomy_df["primary_label"].astype(str).tolist()
    num_classes = len(species_list)
    print(f"Loaded {num_classes} species from taxonomy (IDs treated as strings).")
except Exception as e:
    print(
        f"ERROR: Could not load taxonomy file {cfg.TAXONOMY_PATH}. Cannot proceed. Error: {e}"
    )
    # In a real submission, might want to exit or handle differently
    # For now, we'll let it potentially fail later if species_list is needed

# Define expected columns AFTER loading taxonomy
submission_columns = ["row_id"] + species_list

# 2. Check for Test Audio Files and Initialize Models (if files exist)
print(f"Looking for test audio files in: {cfg.TEST_AUDIO_DIR}")
compiled_models = []  # Initialize model list
test_audio_files = []  # Initialize file list

# Check if the test directory exists before trying to list files
if os.path.exists(cfg.TEST_AUDIO_DIR):
    test_audio_files = [f for f in os.listdir(cfg.TEST_AUDIO_DIR) if f.endswith(".ogg")]
    print(f"Found {len(test_audio_files)} test audio files.")
else:
    print(f"Warning: Test audio directory not found at {cfg.TEST_AUDIO_DIR}")
    print(
        "Assuming this is the notebook validation run. Will generate dummy submission."
    )

# --- Determine which folds to load ---
if cfg.use_specific_folds:
    folds_to_load = cfg.selected_folds
    print(f"Configuration set to load specific folds: {folds_to_load}")
else:
    folds_to_load = list(range(cfg.NUM_FOLDS))
    print(f"Configuration set to load all {cfg.NUM_FOLDS} folds.")

# --- Only load models and run inference if test files are present ---
if test_audio_files:
    print("Initializing OpenVINO and loading selected models...")
    core = ov.Core()
    for fold in folds_to_load:
        model_dir = os.path.join(cfg.MODEL_BASE_DIR, f"fold{fold}")
        model_xml_path = os.path.join(model_dir, f"{cfg.MODEL_NAME}_fold{fold}.xml")
        if os.path.exists(model_xml_path):
            try:
                model = core.read_model(model=model_xml_path)
                # Optional: Print input/output info for debugging one model
                # if fold == 0:
                #     print("Model Inputs:", model.inputs)
                #     print("Model Outputs:", model.outputs)
                compiled_model = core.compile_model(
                    model=model, device_name=cfg.OV_DEVICE
                )
                compiled_models.append(compiled_model)
                print(f"Loaded and compiled model for Fold {fold}")
            except Exception as e:
                print(
                    f"ERROR: Failed to load/compile model for Fold {fold} from {model_xml_path}. Error: {e}"
                )
                # Decide how to handle - exit? proceed with fewer models?
                # For now, we'll let it potentially fail if compiled_models is empty later
        else:
            print(
                f"ERROR: Model file not found for Fold {fold} at {model_xml_path}. Cannot proceed with this fold."
            )

    if not compiled_models:  # Check if any model was loaded successfully
        print("ERROR: No models were successfully loaded. Cannot perform inference.")
        # Exit or handle appropriately
    else:
        # Get input/output tensor names (assuming they are the same for all successfully loaded folds)
        input_layer = compiled_models[0].input(0)
        output_layer = compiled_models[0].output(0)
        print(f"Using Model Input Layer: {input_layer.any_name}")
        print(f"Using Model Output Layer: {output_layer.any_name}")

        # 3. Process Test Files with TTA
        print(
            f"TTA Enabled: {cfg.use_tta}, Variations: {cfg.tta_count if cfg.use_tta else 1}"
        )
        for audio_file in tqdm(test_audio_files, desc="Processing Test Files"):
            audio_path = os.path.join(cfg.TEST_AUDIO_DIR, audio_file)
            soundscape_id = audio_file.replace(".ogg", "")
            full_audio = load_audio(audio_path, sr=cfg.SR)
            if full_audio is None:
                continue

            file_duration = len(full_audio) / cfg.SR

            for target_end_secs in range(
                cfg.WINDOW_SHIFT_SECS,
                int(np.ceil(file_duration / cfg.WINDOW_SHIFT_SECS))
                * cfg.WINDOW_SHIFT_SECS
                + 1,
                cfg.WINDOW_SHIFT_SECS,
            ):
                row_id = f"{soundscape_id}_{target_end_secs}"
                audio_chunk_10s = get_centered_audio_chunk(
                    full_audio, target_end_secs, cfg.DURATION_SECS, cfg.SR
                )

                # --- Generate base spectrogram once (H, W shape) ---
                # *Corrected: audio_to_melspec now returns (H, W) spec*
                base_mel_spec = audio_to_melspec(
                    audio_chunk_10s, cfg
                )  # Get (H, W) spec

                # --- Store predictions for each fold after averaging TTA ---
                ensembled_probs_per_fold = []

                # Loop through folds
                for fold_idx, compiled_model in enumerate(compiled_models):
                    tta_predictions_for_this_fold = (
                        []
                    )  # Store TTA results for *this* fold
                    num_tta_to_run = cfg.tta_count if cfg.use_tta else 1

                    # --- Inner loop for TTA ---
                    for tta_idx in range(num_tta_to_run):
                        try:
                            # Apply TTA to the base spectrogram
                            augmented_spec = apply_tta(
                                base_mel_spec, tta_idx
                            )  # Shape (H, W)

                            # Prepare input tensor (add batch and channel dims)
                            # *Corrected: Add dims here*
                            input_tensor = augmented_spec[
                                np.newaxis, np.newaxis, :, :
                            ]  # Shape (1, 1, H, W)

                            # Run inference for this TTA variation on this fold
                            infer_request = compiled_model.create_infer_request()
                            results = infer_request.infer(
                                inputs={input_layer.any_name: input_tensor}
                            )
                            logits = results[output_layer][
                                0
                            ]  # Get logits, remove batch dim
                            probs = 1 / (
                                1 + np.exp(-logits)
                            )  # Convert to probabilities
                            tta_predictions_for_this_fold.append(probs)
                        except Exception as e:
                            print(
                                f"ERROR during TTA {tta_idx} inference for Fold {fold_idx} on {row_id}: {e}"
                            )
                            pass  # Skip this specific TTA prediction on error

                    # --- Average TTA predictions FOR THIS FOLD ---
                    if tta_predictions_for_this_fold:
                        fold_avg_tta_probs = np.mean(
                            np.array(tta_predictions_for_this_fold), axis=0
                        )
                        ensembled_probs_per_fold.append(fold_avg_tta_probs)
                    else:
                        print(
                            f"Warning: No successful TTA predictions for Fold {fold_idx} on {row_id}."
                        )
                        # Optional: Append NaNs or default values if needed
                        # ensembled_probs_per_fold.append(np.full((num_classes,), np.nan))

                # --- Final Ensemble across folds ---
                if len(ensembled_probs_per_fold) > 0:
                    # Stack the TTA-averaged predictions from each fold
                    all_fold_avg_probs = np.array(ensembled_probs_per_fold)

                    # Apply final fold ensemble (mean or min)
                    # Using mean as previously decided
                    final_ensembled_probs = np.mean(all_fold_avg_probs, axis=0)
                    # final_ensembled_probs = np.min(all_fold_avg_probs, axis=0) # Alternative: min

                    # Store prediction row
                    prediction_row = {"row_id": row_id}
                    for species, prob in zip(species_list, final_ensembled_probs):
                        prediction_row[species] = prob
                    all_predictions.append(prediction_row)
                else:
                    print(
                        f"Warning: No successful predictions for {row_id} across any fold after TTA."
                    )

            del full_audio, base_mel_spec  # Clean up per file
            gc.collect()

# 4. Create and Save Submission File
print("Preparing final submission file...")
if all_predictions:  # If we processed files and got predictions
    submission_df = pd.DataFrame(all_predictions)
    # Ensure all expected columns exist, fill missing with 0 (if any somehow got dropped)
    for col in submission_columns:
        if col not in submission_df.columns:
            print(f"Warning: Column '{col}' missing in predictions, adding with zeros.")
            if col == "row_id":
                continue  # Should always exist if all_predictions is not empty
            submission_df[col] = 0.0
    # Reorder columns
    submission_df = submission_df[submission_columns]
    print(f"Saving actual predictions to: {cfg.OUTPUT_SUB_PATH}")
    submission_df.to_csv(cfg.OUTPUT_SUB_PATH, index=False)
else:  # If no test files were found or processed
    print("No test files processed. Creating submission from sample submission file.")
    try:
        # Copy the sample submission file as the output
        shutil.copyfile(cfg.SAMPLE_SUB_PATH, cfg.OUTPUT_SUB_PATH)
        print(f"Copied {cfg.SAMPLE_SUB_PATH} to {cfg.OUTPUT_SUB_PATH}")
    except Exception as e:
        print(
            f"ERROR: Failed to copy sample submission file. Please ensure {cfg.SAMPLE_SUB_PATH} exists. Error: {e}"
        )
        # As a last resort, create a minimal header file
        if species_list:  # Check if we have species list
            minimal_df = pd.DataFrame(columns=submission_columns)
            minimal_df.to_csv(cfg.OUTPUT_SUB_PATH, index=False)
            print(
                f"Created minimal submission file with headers at: {cfg.OUTPUT_SUB_PATH}"
            )


def smooth_submission(submission_path, submission_columns):
    """
    Post-process the submission CSV by smoothing predictions to enforce temporal consistency.
    (Code copied from reference notebook)
    """
    print("Smoothing submission predictions...")
    sub = pd.read_csv(submission_path)
    # Make sure species_list contains the column names correctly (as strings)
    cols = [col for col in submission_columns if col != "row_id"]  # Get species columns
    groups = sub["row_id"].str.rsplit("_", n=1).str[0].values
    unique_groups = np.unique(groups)

    for group in tqdm(unique_groups, desc="Smoothing Groups"):  # Add tqdm for progress
        idx = np.where(groups == group)[0]
        if len(idx) <= 1:
            continue  # Cannot smooth if only one row

        sub_group = sub.iloc[idx].copy()
        predictions = sub_group[cols].values.astype(
            np.float64
        )  # Ensure float64 for precision
        new_predictions = predictions.copy()

        # Smooth the predictions using neighboring segments
        new_predictions[0] = (predictions[0] * 0.8) + (predictions[1] * 0.2)
        new_predictions[-1] = (predictions[-1] * 0.8) + (predictions[-2] * 0.2)
        for i in range(1, predictions.shape[0] - 1):
            new_predictions[i] = (
                (predictions[i - 1] * 0.2)
                + (predictions[i] * 0.6)
                + (predictions[i + 1] * 0.2)
            )

        # Replace the smoothed values in the original submission dataframe
        sub.iloc[idx, sub.columns.get_indexer(cols)] = (
            new_predictions  # Use get_indexer for safety
        )

    sub.to_csv(submission_path, index=False)  # Overwrite with smoothed version
    print(f"Smoothed submission saved back to {submission_path}")


print("Applying temporal smoothing...")
smooth_submission(cfg.OUTPUT_SUB_PATH, submission_columns)

print("Inference finished successfully!")

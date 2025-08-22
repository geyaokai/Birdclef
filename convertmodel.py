import os
import torch
import torch.nn as nn  # Needed for BirdCLEFModel definition
import timm  # Needed for BirdCLEFModel definition
import pandas as pd  # Needed for BirdCLEFModel definition (taxonomy)
import onnx
import openvino as ov

# We still need openvino.runtime for save_model later,
# but usually 'import openvino as ov' makes ov.runtime accessible.
# If save_model fails later, we might need 'import openvino.runtime' separately.
import gc

print(f"Torch version: {torch.__version__}")
print(f"ONNX version: {onnx.__version__}")
print(f"OpenVINO version: {ov.__version__}")

# --- 1. Define CFG and Model Class for Inference ---
# (Ensure these definitions match your training script, but adjusted for inference)


class CFG_Inference:
    # Paths (adjust if needed, but OUTPUT_DIR is important for finding models)
    OUTPUT_DIR = "kaggle/working/"
    taxonomy_csv = (
        "kaggle/myinput/birdclef-2025/taxonomy.csv"  # Needed to get num_classes
    )

    # Model settings for loading structure
    model_name = "efficientnet_b0"
    pretrained = False  # Load OUR weights, not timm's pretrained
    in_channels = 1
    num_classes = 182  # Default, will try to load from taxonomy
    TARGET_SHAPE = (256, 256)  # Needed for dummy input shape

    # Device for model loading (can be CPU for conversion)
    device = "cpu"  # "cuda" if torch.cuda.is_available() else "cpu"


# --- BirdCLEFModel Class (Copy the exact definition from your training script) ---
# Make sure to adjust it slightly for inference:
# - Set dropout rates to 0.0 in __init__
# - Simplify forward pass (no targets, no mixup)


class BirdCLEFModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # Dynamically get num_classes or use default
        try:
            taxonomy_df = pd.read_csv(cfg.taxonomy_csv)
            self.num_classes = len(taxonomy_df)
        except Exception as e:
            print(
                f"Warning: Could not load taxonomy from {cfg.taxonomy_csv}. Using default num_classes={cfg.num_classes}. Error: {e}"
            )
            self.num_classes = cfg.num_classes
        self.cfg.num_classes = self.num_classes  # Update cfg instance

        self.backbone = timm.create_model(
            cfg.model_name,
            pretrained=cfg.pretrained,  # Should be False from CFG_Inference
            in_chans=cfg.in_channels,
            drop_rate=0.0,  # <<< Set to 0 for inference
            drop_path_rate=0.0,  # <<< Set to 0 for inference
        )

        if hasattr(self.backbone, "classifier"):
            backbone_out = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
        elif hasattr(self.backbone, "fc"):
            backbone_out = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            try:
                backbone_out = self.backbone.get_classifier().in_features
                self.backbone.reset_classifier(0, "")
            except AttributeError:
                raise ValueError(
                    f"Cannot determine output features for {cfg.model_name}"
                )

        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(backbone_out, self.num_classes)

    # Simplified forward for inference
    def forward(self, x):
        features = self.backbone.forward_features(x)
        if isinstance(features, dict):
            features = features["features"]  # Handle potential dict output
        pooled_features = self.pooling(features).flatten(1)
        logits = self.classifier(pooled_features)
        return logits


# --- 2. Setup Paths and Parameters ---
cfg_inf = CFG_Inference()
folds_to_convert = [0, 1, 2, 3, 4]

# Define output directories for intermediate and final formats
onnx_output_dir = os.path.join(cfg_inf.OUTPUT_DIR, "onnx_models")
openvino_output_dir = os.path.join(cfg_inf.OUTPUT_DIR, "openvino_models")
os.makedirs(onnx_output_dir, exist_ok=True)
os.makedirs(openvino_output_dir, exist_ok=True)

# Define expected input shape for the model
batch_size = 1  # Use batch size 1 for export, can often be made dynamic later
input_shape = (
    batch_size,
    cfg_inf.in_channels,
    cfg_inf.TARGET_SHAPE[0],
    cfg_inf.TARGET_SHAPE[1],
)
# Create a dummy input tensor matching the shape and type
dummy_input = torch.randn(input_shape, dtype=torch.float32).to(cfg_inf.device)

# --- 3. Conversion Loop ---
for fold in folds_to_convert:
    print(f"\n===== Processing Fold {fold} =====")

    # Construct paths
    pytorch_model_path = os.path.join(
        cfg_inf.OUTPUT_DIR, f"{cfg_inf.model_name}_fold{fold}_best.pth"
    )
    onnx_model_path = os.path.join(
        onnx_output_dir, f"{cfg_inf.model_name}_fold{fold}.onnx"
    )
    # OpenVINO IR files will be saved in a dedicated sub-directory per fold
    openvino_fold_dir = os.path.join(openvino_output_dir, f"fold{fold}")
    # The name inside the directory will be based on the ONNX name
    openvino_model_name = f"{cfg_inf.model_name}_fold{fold}"  # Name for .xml/.bin

    # --- Step 3a: Load PyTorch Model ---
    if not os.path.exists(pytorch_model_path):
        print(f"Skipping Fold {fold}: Weight file not found at {pytorch_model_path}")
        continue

    print(f"Loading PyTorch model structure...")
    model = BirdCLEFModel(cfg_inf).to(cfg_inf.device)

    print(f"Loading weights from {pytorch_model_path}...")
    try:
        model.load_state_dict(
            torch.load(pytorch_model_path, map_location=cfg_inf.device)
        )
        model.eval()  # Set to evaluation mode
        print("PyTorch model loaded successfully.")
    except Exception as e:
        print(f"Error loading weights for Fold {fold}: {e}")
        del model  # Clean up
        gc.collect()
        continue

    # --- Step 3b: Export to ONNX ---
    print(f"Exporting Fold {fold} model to ONNX: {onnx_model_path}")
    try:
        torch.onnx.export(
            model,  # model being run
            dummy_input,  # model input (or a tuple for multiple inputs)
            onnx_model_path,  # where to save the model
            export_params=True,  # store the trained parameter weights inside the model file
            opset_version=11,  # the ONNX version to export the model to
            do_constant_folding=True,  # whether to execute constant folding for optimization
            input_names=["input"],  # the model's input names
            output_names=["output"],  # the model's output names
            dynamic_axes={
                "input": {0: "batch_size"},  # variable length axes
                "output": {0: "batch_size"},
            },
        )
        print("ONNX export successful.")

        # Optional: Verify ONNX model
        onnx_model = onnx.load(onnx_model_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model checked successfully.")

    except Exception as e:
        print(f"Error exporting Fold {fold} to ONNX: {e}")
        del model  # Clean up
        gc.collect()
        continue

    # --- Step 3c: Convert ONNX to OpenVINO IR (Using NEW API) ---
    print(
        f"Converting ONNX model to OpenVINO IR using new API (saving to {openvino_fold_dir})..."
    )
    try:
        # 1. Use the new conversion function directly from 'ov' (openvino package)
        ov_model = ov.convert_model(onnx_model_path)  # No output_dir here

        # 2. Manually save the converted model using ov.save_model
        output_xml_path = os.path.join(openvino_fold_dir, f"{openvino_model_name}.xml")
        os.makedirs(openvino_fold_dir, exist_ok=True)
        # ov.save_model should be correct as it's often in openvino.runtime or directly under ov
        ov.save_model(ov_model, output_xml_path)

        print(
            f"OpenVINO IR conversion successful for Fold {fold}. Files saved as {output_xml_path} (and .bin)"
        )

    except Exception as e:
        print(f"Error converting Fold {fold} ONNX to OpenVINO IR using new API: {e}")
        # Continue to the next fold even if OpenVINO conversion fails

    # --- Clean up model from memory ---
    del model
    if "ov_model" in locals():
        del ov_model  # Delete OpenVINO model if it exists
    gc.collect()
    if cfg_inf.device == "cuda":
        torch.cuda.empty_cache()


print("\n===== Conversion process finished =====")
print(f"ONNX models saved in: {onnx_output_dir}")
print(f"OpenVINO IR models saved in subdirectories within: {openvino_output_dir}")

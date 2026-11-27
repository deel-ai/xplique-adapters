"""Script to run holistic CRAFT analysis on object detection models."""
import argparse
import os
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from pycocotools.coco import COCO

import xplique
from xplique.concepts import HolisticCraftTf as CraftTf
from xplique.concepts import HolisticCraftTorch as CraftTorch
from xplique.plots import plot_image_detections
from xplique.utils_functions.object_detection import _box_iou
from xplique.utils_functions.object_detection.base.box_manager import BoxFormat, NumpyBoxManager
import tensorflow as tf

from xplique_adapters.concepts.torch.latent_data_yolox import YoloXExtractorBuilder

# Prevent TensorFlow from pre-allocating all GPU memory
_tf_gpus = tf.config.experimental.list_physical_devices('GPU')
for _gpu in _tf_gpus:
    tf.config.experimental.set_memory_growth(_gpu, True)

MODEL_CONFIGS = {
    "detr": {
        "image_size": (800, 800),
        "use_weights_transform": False,
        "custom_normalize": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        "box_format": BoxFormat.XYXY,
        "normalized": True,
        "confidence": 0.5,
        "default_num_images": 500,
        "default_start_offset": 0,
        "batch_size": 1,
    },
    "retinanet": {
        "image_size": (800, 800),
        "use_weights_transform": True,
        "box_format": BoxFormat.XYXY,
        "normalized": False,
        "confidence": 0.3,
        "default_num_images": 100,
        "default_start_offset": 0,
        "extraction_layer": -1,
        "batch_size": 1,
    },
    "fasterrcnn": {
        "image_size": (800, 800),
        "use_weights_transform": True,
        "box_format": BoxFormat.XYXY,
        "normalized": False,
        "confidence": 0.5,
        "default_num_images": 100,
        "default_start_offset": 0,
        "extraction_layer": -1,
    },
    "fcos": {
        "image_size": (800, 800),
        "use_weights_transform": True,
        "box_format": BoxFormat.XYXY,
        "normalized": False,
        "confidence": 0.5,
        "default_num_images": 100,
        "default_start_offset": 0,
        "extraction_layer": -1,
    },
    "ssd": {
        "image_size": (320, 320),
        "use_weights_transform": True,
        "box_format": BoxFormat.XYXY,
        "normalized": False,
        "confidence": 0.3,
        "default_num_images": 100,
        "default_start_offset": 0,
        "extraction_layer": 2,
    },
    "yolo11": {
        "model_path": "yolo11n.pt",
        "image_size": (640, 640),
        "use_weights_transform": False,
        "custom_transform": "yolo",
        "box_format": BoxFormat.XYXY,
        "normalized": False,
        "confidence": 0.5,
        "default_num_images": 100,
        "default_start_offset": 0,
        "extraction_layer": 10,
        "batch_size": 1,
    },
    "yolo26": {
        "model_path": "yolo26n.pt",
        "image_size": (640, 640),
        "use_weights_transform": False,
        "custom_transform": "yolo",
        "box_format": BoxFormat.XYXY,
        "normalized": False,
        "confidence": 0.5,
        "default_num_images": 100,
        "default_start_offset": 0,
        "extraction_layer": 10,
        "batch_size": 1,
    },
    "yolox": {
        "image_size": (640, 640),
        "use_weights_transform": False,
        "box_format": BoxFormat.XYXY,
        "normalized": False,
        "confidence": 0.1,
        "default_num_images": 100,
        "default_start_offset": 0,
        "extraction_layer": -1,
        "batch_size": 1,
        "checkpoint_path": None,
        "default_nmf_type": "oc_semi_nmf",
    },
}

COCO_CLASSES = [
    'N/A', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A',
    'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack',
    'umbrella', 'N/A', 'N/A', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis',
    'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'N/A', 'wine glass',
    'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
    'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table', 'N/A',
    'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]

PASCAL_VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
    'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
    'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]


def parse_args():
    """Parse command-line arguments for object detection CRAFT analysis."""
    parser = argparse.ArgumentParser(description="Run CRAFT on object detection models")
    parser.add_argument("--framework", type=str, default="torch",
                        choices=["torch", "tf"],
                        help="Framework to use: 'torch' or 'tf' (default: torch)")
    parser.add_argument("--model", type=str, required=True,
                        choices=[
                            "detr", "retinanet", "fasterrcnn",
                            "fcos", "ssd", "yolo11", "yolo26", "yolox"
                        ],
                        help="Model to use")
    parser.add_argument("--class_name", type=str, default="giraffe",
                        help="COCO class name to analyze")
    parser.add_argument("--num_images", type=int, default=None,
                        help="Number of images to load (default: model-specific)")
    parser.add_argument("--start_offset", type=int, default=None,
                        help="Starting index in COCO dataset (default: model-specific)")
    parser.add_argument("--num_concepts", type=int, default=10,
                        help="Number of concepts for CRAFT")
    parser.add_argument("--nmf_type", type=str, default=None,
                        choices=["sklearn", "oc_semi_nmf"],
                        help="NMF factorizer type")
    parser.add_argument("--extraction_layer", type=int, default=None,
                        help="Layer index for feature extraction (default: model-specific)")
    parser.add_argument("--extraction_location", type=str, default="resnet",
                        choices=["resnet", "fpn"],
                        help=(
                            "Extraction location for FPN-based models "
                            "(fasterrcnn/retinanet/fcos): 'resnet' or 'fpn' "
                            "(default: resnet)"
                        ))
    parser.add_argument("--num_images_sobol", type=int, default=5,
                        help=(
                            "Number of images to use for Sobol attribution "
                            "(default: 5, 0 to skip)"
                        ))
    parser.add_argument("--num_images_gradient_input", type=int, default=20,
                        help="Number of images to use for Gradient Input attribution (default: 20)")
    parser.add_argument("--local-importance", action="store_true",
                        help=(
                            "Compute importance on only the display image "
                            "(requires --display-image)"
                        ))
    parser.add_argument("--display-image", type=str, default=None,
                        help=(
                            "Path to image to display concepts on "
                            "(default: uses first image from dataset)"
                        ))
    parser.add_argument("--skip-feature-viz", action="store_true",
                        help="Skip feature visualization step")
    parser.add_argument("--feature-viz-nb-top-concepts", type=int, default=4,
                        help="Number of top concepts to visualize (default: 4)")
    parser.add_argument("--feature-viz-total-steps", type=int, default=100,
                        help="Optimization steps per feature visualization (default: 100)")
    parser.add_argument("--feature-viz-crops-per-iteration", type=int, default=2,
                        help="Crops optimized per iteration (default: 2)")
    parser.add_argument("--confidence", type=float, default=None,
                        help=(
                            "Confidence threshold for filtering boxes "
                            "(overrides model defaults)"
                        ))
    parser.add_argument(
        "--yolox-checkpoint",
        default=None,
        help=("Optional local YOLOX-m checkpoint; default downloads and caches "
              "the pretrained weights"),
    )
    parser.add_argument("--detect-only", action="store_true",
                        help="Only generate detection visualizations, skip CRAFT analysis")
    parser.add_argument("--skip-importance", action="store_true",
                        help="Skip importance estimation step")
    parser.add_argument("--dataset-split", type=str, default="val2017",
                        choices=["val2017", "train2017"],
                        help=(
                            "COCO dataset split to use: 'val2017' or 'train2017' "
                            "(default: val2017)"
                        ))
    args = parser.parse_args()

    # Validate framework-specific constraints
    if args.framework == "tf":
        if args.model != "retinanet":
            parser.error("TensorFlow framework only supports 'retinanet' model")
        if not args.skip_feature_viz:
            print("WARNING: Feature visualization not available for TensorFlow, skipping...")
            args.skip_feature_viz = True

    # Validate importance estimation constraints
    if not args.skip_importance and args.local_importance:
        if args.display_image is None:
            parser.error("When --local-importance is set, --display-image must be provided")

    return args


def load_model(model_name, config, device, framework="torch"):
    """Load and return the specified object detection model."""
    if framework == "tf":
        # TensorFlow models
        if model_name == "retinanet":
            from keras_cv.models import RetinaNet
            model = RetinaNet.from_preset("retinanet_resnet50_pascalvoc")
            return model
    # PyTorch models
    if model_name == "detr":
        model = torch.hub.load(
            'facebookresearch/detr',
            'detr_resnet50',
            pretrained=True
        ).to(device)
        model.eval()
        return model

    if model_name == "retinanet":
        from torchvision.models.detection import (
            retinanet_resnet50_fpn_v2,
            RetinaNet_ResNet50_FPN_V2_Weights
        )
        weights = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
        model = retinanet_resnet50_fpn_v2(weights=weights)
        model.eval()
        model = model.to(device)
        return model, weights

    if model_name == "fasterrcnn":
        from torchvision.models.detection import (
            fasterrcnn_resnet50_fpn,
            FasterRCNN_ResNet50_FPN_Weights
        )
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        model = fasterrcnn_resnet50_fpn(weights=weights)
        model.eval()
        model = model.to(device)
        return model, weights

    if model_name == "fcos":
        from torchvision.models.detection import fcos_resnet50_fpn, FCOS_ResNet50_FPN_Weights
        weights = FCOS_ResNet50_FPN_Weights.DEFAULT
        model = fcos_resnet50_fpn(weights=weights, box_score_thresh=0.9)
        model.eval()
        model = model.to(device)
        return model, weights

    if model_name == "ssd":
        from torchvision.models.detection import (
            ssdlite320_mobilenet_v3_large,
            SSDLite320_MobileNet_V3_Large_Weights
        )
        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        model = ssdlite320_mobilenet_v3_large(weights=weights)
        model.eval()
        model = model.to(device)
        return model, weights

    if model_name == "yolox":
        try:
            from yolox.models.build import yolox_m
        except ImportError as error:
            raise ImportError("Install upstream YOLOX separately; see README.md.") from error

        checkpoint_path = config.get("checkpoint_path")
        if checkpoint_path is not None and not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"YOLOX checkpoint not found: {checkpoint_path}")
        model = yolox_m(pretrained=checkpoint_path is None, device=str(device))
        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint.get("model", checkpoint))
        return model.eval(), None

    if model_name in ["yolo11", "yolo26"]:
        from ultralytics import YOLO
        model = YOLO(config["model_path"]).to(device)
        return model

# pylint: disable=too-many-return-statements,inconsistent-return-statements,import-outside-toplevel
def build_latent_extractor(model_name, model, config, device, framework="torch",
                           extraction_location="resnet"):
    """Build and return a latent feature extractor for the specified model."""
    if framework == "tf":
        # TensorFlow extractors
        if model_name == "retinanet":
            from xplique_adapters.concepts.tf.latent_data_retinanet import RetinaNetExtractorBuilder
            nb_classes = len(PASCAL_VOC_CLASSES)
            return RetinaNetExtractorBuilder.build(
                model=model,
                nb_classes=nb_classes,
                index_activations=config["extraction_layer"],
                batch_size=config["batch_size"]
            )
    # PyTorch extractors
    if model_name == "detr":
        from xplique_adapters.concepts.torch.latent_data_detr import DetrExtractorBuilder
        return DetrExtractorBuilder.build(
            model=model,
            device=device,
            batch_size=config["batch_size"],
        )

    if model_name == "retinanet":
        from xplique_adapters.concepts.torch.latent_data_retinanet import RetinaNetExtractorBuilder
        nb_classes = len(COCO_CLASSES)
        return RetinaNetExtractorBuilder.build(
            model,
            device=device,
            nb_classes=nb_classes,
            extraction_layer=config["extraction_layer"],
        )

    if model_name == "fasterrcnn":
        from xplique_adapters.concepts.torch.latent_data_faster_rcnn import (
            FasterRcnnExtractorBuilder
        )
        nb_classes = len(COCO_CLASSES)
        return FasterRcnnExtractorBuilder.build(
            model, device=device,
            nb_classes=nb_classes,
            extraction_layer=config["extraction_layer"],
            extraction_location=extraction_location
        )

    if model_name == "fcos":
        from xplique_adapters.concepts.torch.latent_data_fcos import FcosExtractorBuilder
        return FcosExtractorBuilder.build(model, device=device)

    if model_name == "ssd":
        from xplique_adapters.concepts.torch.latent_data_ssd import SSDExtractorBuilder
        nb_classes = len(COCO_CLASSES)
        return SSDExtractorBuilder.build(model, device=device,
                                         nb_classes=nb_classes,
                                         extraction_layer=config["extraction_layer"])

    if model_name in ["yolo11", "yolo26"]:
        from xplique_adapters.concepts.torch.latent_data_yolo import (
            YoloExtractorBuilder,
            YoloExtractorMode,
        )

        detection_model = model.model
        # Ultralytics COCO heads use contiguous class IDs; do not use the
        # sparse torchvision-style COCO_CLASSES table here.
        nb_classes = len(model.names)
        head_nc = detection_model.model[-1].nc
        assert head_nc == nb_classes, (
            f"YOLO class count mismatch: head nc={head_nc}, names={nb_classes}"
        )
        mode = (
            YoloExtractorMode.ONE_TO_ONE
            if model_name == "yolo26"
            else YoloExtractorMode.ONE_TO_MANY
        )
        return YoloExtractorBuilder.build(
            detection_model,
            extraction_layer=config["extraction_layer"],
            batch_size=config["batch_size"],
            nb_classes=nb_classes,
            mode=mode,
        )

    if model_name == "yolox":
        return YoloXExtractorBuilder.build(
            model,
            extraction_layer=config["extraction_layer"],
            batch_size=config["batch_size"],
            device=str(device),
        )


def preprocess_images(raw_images, model_name, config, weights=None, framework="torch"):
    # pylint: disable=import-outside-toplevel
    """Preprocess images for the specified model and framework."""
    # check if the channels number is 3
    raw_images = [img.convert("RGB") if img.mode != "RGB" else img for img in raw_images]

    if framework == "tf":
        # TensorFlow preprocessing
        import tensorflow as tf
        images_size = (640, 640)
        input_arrays = []
        for img in raw_images:
            img_resized = img.resize(images_size)
            img_np = np.array(img_resized, dtype=np.float32)
            input_arrays.append(img_np)
        input_tensor = tf.stack(input_arrays, axis=0)
        return input_tensor
    # PyTorch preprocessing
    if config["use_weights_transform"]:
        preprocess = weights.transforms()
        if config["image_size"] is not None:
            input_tensors = [img.resize(config["image_size"]) for img in raw_images]
        else:
            input_tensors = raw_images
        input_tensors = [preprocess(img) for img in input_tensors]
        input_tensor = torch.stack(input_tensors, dim=0)
    elif model_name == "yolox":
        from yolox.data.data_augment import preproc

        input_tensor = torch.stack([
            torch.from_numpy(preproc(np.asarray(img)[..., ::-1], config["image_size"])[0])
            for img in raw_images
        ])
    elif model_name in ["yolo11", "yolo26"]:
        if config["image_size"] is not None:
            transform = T.Compose([T.Resize(config["image_size"]), T.ToTensor()])
        else:
            transform = T.Compose([
                T.ToTensor()
            ])
        input_tensors = [transform(img).unsqueeze(0) for img in raw_images]
        input_tensor = torch.cat(input_tensors, dim=0)
    else:
        # DETR and similar models
        if config["image_size"] is not None:
            transform = T.Compose([
                T.Resize(config["image_size"]),
                T.ToTensor(),
                T.Normalize(config["custom_normalize"][0], config["custom_normalize"][1])
            ])
        else:
            transform = T.Compose([
                T.ToTensor(),
                T.Normalize(config["custom_normalize"][0], config["custom_normalize"][1])
            ])
        input_tensors = [transform(img).unsqueeze(0) for img in raw_images]
        input_tensor = torch.cat(input_tensors, dim=0)

    return input_tensor


def mask_yolox_padding(coeffs_u, images, canvas_size):
    canvas_h, canvas_w = canvas_size
    map_h, map_w = coeffs_u.shape[1:3]
    coeffs_u = coeffs_u.copy()
    for idx, image in enumerate(images):
        scale = min(canvas_h / image.height, canvas_w / image.width)
        valid_h = int(np.ceil(int(image.height * scale) * map_h / canvas_h))
        valid_w = int(np.ceil(int(image.width * scale) * map_w / canvas_w))
        coeffs_u[idx, valid_h:] = 0
        coeffs_u[idx, :, valid_w:] = 0
    return coeffs_u


def get_class_names(model_name, model, framework="torch"):
    """Get the class names for the specified model and framework."""
    if framework == "tf":
        # TensorFlow RetinaNet uses PASCAL VOC classes
        return PASCAL_VOC_CLASSES
    # PyTorch models
    if model_name == "yolox":
        return [name for name in COCO_CLASSES if name != "N/A"]
    if model_name in ["yolo11", "yolo26"]:
        names = model.names
        return [names[class_id] for class_id in range(len(names))]
    return COCO_CLASSES


def create_factorizer(nmf_type, num_concepts, device):
    # pylint: disable=import-outside-toplevel
    """Create a factorizer based on the NMF type."""
    if nmf_type == "sklearn":
        return None
    if nmf_type == "oc_semi_nmf":
        from overcomplete.optimization import SemiNMF
        from xplique.concepts.torch.factorizer import OvercompleteFactorizer
        return OvercompleteFactorizer(
            optimizer_class=SemiNMF,
            nb_concepts=num_concepts,
            device=device
        )
    return None


def plot_concepts_feature_viz(craft, _input_tensor, indices_to_plot, device,
                              model_input_size, output_dir, suffix="", file_number=10,
                              crops_per_iteration=2, total_steps=100, model_name=None):
    """Generate and save feature visualizations for selected concepts."""
    from horama import maco, plot_maco

    def objective(images, concept_id=0):
        if model_name == "yolox":
            images = images.flip(1).clamp(0, 1) * 255.0
        latent_data_and_coeffs_u = craft.encode(images, differentiable=True)
        coeffs_u_list = [pair.coeffs_u for pair in latent_data_and_coeffs_u]
        coeffs_u = torch.cat(coeffs_u_list)
        return torch.mean(coeffs_u[:, :, :, concept_id])

    def objective_for_concept(concept_id):
        return partial(objective, concept_id=concept_id)

    n = len(indices_to_plot)
    _fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))

    maco_kwargs = {"values_range": (0.0, 1.0)} if model_name == "yolox" else {}
    for i, idx in enumerate(indices_to_plot):
        image1, alpha1 = maco(objective_for_concept(idx), model_input_size=model_input_size,
                             crops_per_iteration=crops_per_iteration, device=device,
                             total_steps=total_steps,
                             noise=0.5, box_size=(0.30, 0.35), **maco_kwargs)
        ax = axes[i] if n > 1 else axes
        plt.sca(ax)
        plot_maco(image1, alpha1)
        ax.set_title(f"Concept {idx}")

    plt.tight_layout()
    suffix_str = f"_{suffix}" if suffix else ""
    output_path = os.path.join(output_dir, f"{file_number:02d}_feature_viz{suffix_str}.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def run_craft(args, output_dir=None, device_override=None):
    # pylint: disable=too-many-branches,too-many-statements
    """Main function to run object detection holistic CRAFT analysis."""
    config = MODEL_CONFIGS[args.model].copy()
    if args.model == "yolox":
        config["checkpoint_path"] = args.yolox_checkpoint
    nmf_type = args.nmf_type or config.get("default_nmf_type", "sklearn")

    # # Override config for TensorFlow framework
    # if args.framework == "tf" and args.model == "retinanet":
    #     # TF RetinaNet uses normalized boxes
    #     config = config.copy()
    #     config["normalized"] = True

    num_images = (
        args.num_images if args.num_images is not None
        else config["default_num_images"]
    )
    start_offset = (
        args.start_offset if args.start_offset is not None
        else config["default_start_offset"]
    )

    # Override extraction_layer if provided via CLI
    if args.extraction_layer is not None and "extraction_layer" in config:
        config["extraction_layer"] = args.extraction_layer

    # Override confidence values if provided via CLI
    if args.confidence is not None:
        config["confidence"] = args.confidence

    nmf_suffix = "" if nmf_type == "sklearn" else f"_{nmf_type}"
    confidence_suffix = (
        "" if args.confidence is None else f"_conf{args.confidence}"
    )
    extraction_location_suffix = (
        "" if args.extraction_location == "resnet"
        else f"_{args.extraction_location}"
    )
    extraction_layer_suffix = (
        "" if args.extraction_layer is None
        else f"_layer{args.extraction_layer}"
    )
    dataset_suffix = "" if args.dataset_split == "val2017" else "_train"
    output_dir_name = (
        f"{args.framework}_{args.model}_craft"
        f"{nmf_suffix}{extraction_location_suffix}"
        f"{extraction_layer_suffix}_{args.class_name}"
        f"{confidence_suffix}{dataset_suffix}"
    )

    if output_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, output_dir_name)
    os.makedirs(output_dir, exist_ok=True)

    # Device handling: PyTorch uses device, TensorFlow doesn't need it
    if args.framework == "torch":
        device = device_override or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(f"Using device: {device}")
    else:
        device = None
        print("Using TensorFlow framework")

    # Skip loading COCO dataset if only detecting on a specific display image
    if args.detect_only and args.display_image is not None:
        print("\n" + "="*80)
        print("DETECT-ONLY MODE: Skipping COCO dataset loading")
        print("="*80)
        # Create dummy raw_images list - will be replaced by display image later
        raw_images = []
    else:
        print("\n" + "="*80)
        print("1. Loading Images with Specified Class")
        print("="*80)

        coco_root = os.path.expanduser('~/data/coco')
        image_dir = os.path.join(coco_root, args.dataset_split)
        annotation_file = os.path.join(
            coco_root, 'annotations',
            f'instances_{args.dataset_split}.json'
        )

        print("Loading COCO annotations...")
        coco = COCO(annotation_file)

        cat_ids = coco.getCatIds(catNms=[args.class_name])
        img_ids = coco.getImgIds(catIds=cat_ids)
        print(f"Found {len(img_ids)} images containing '{args.class_name}' class")

        selected_img_ids = img_ids[start_offset:start_offset + num_images]
        print(f"Selected {len(selected_img_ids)} images for processing (offset: {start_offset})")

        raw_images = []
        for img_id in selected_img_ids:
            img_info = coco.loadImgs(img_id)[0]
            img_path = os.path.join(image_dir, img_info['file_name'])
            raw_images.append(Image.open(img_path))

        print("\n" + "="*80)
        print("2. Displaying All Loaded Images")
        print("="*80)

        num_display = min(len(raw_images), 20)
        cols = 4
        rows = (num_display + cols - 1) // cols

        _fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows))
        axes = axes.flatten() if num_display > 1 else [axes]

        for idx in range(num_display):
            axes[idx].imshow(raw_images[idx])
            axes[idx].set_title(f'Image {idx}')
            axes[idx].axis('off')

        for idx in range(num_display, len(axes)):
            axes[idx].axis('off')
        # print the filenames displayed
        for idx in range(num_display):
            print(f'Image {idx}: {raw_images[idx].filename}')

        plt.tight_layout()
        output_path = os.path.join(output_dir, "01_loaded_images.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()

    print("\n" + "="*80)
    print(f"3. Loading {args.model.upper()} Model")
    print("="*80)

    model_result = load_model(args.model, config, device, framework=args.framework)
    if isinstance(model_result, tuple):
        model, weights = model_result
    else:
        model = model_result
        weights = None

    print(f"{args.model.upper()} model loaded successfully")

    classes_names = get_class_names(args.model, model, framework=args.framework)

    label_to_color = {
        f'{args.class_name}': 'r',
    }

    # Skip preprocessing if no images loaded (detect-only mode with display image)
    if len(raw_images) > 0:
        print("\n" + "="*80)
        print("Preprocessing Images")
        print("="*80)

        input_tensor = preprocess_images(
            raw_images, args.model, config, weights,
            framework=args.framework
        )
        if args.framework == "torch":
            input_tensor = input_tensor.to(device)

        print(f"Batched input tensor shape: {input_tensor.shape}")
        print(f"Number of images: {len(raw_images)}")
    else:
        input_tensor = None
        print("\n" + "="*80)
        print("Skipping batch preprocessing (detect-only mode)")
        print("="*80)
    print("\n" + "="*80)
    print("4. Loading Latent Extractor")
    print("="*80)

    latent_extractor = build_latent_extractor(
        args.model, model, config, device,
        framework=args.framework,
        extraction_location=args.extraction_location
    )
    print("Latent extractor built successfully")

    print("\n" + "="*80)
    print("5. Loading Display Image for Concept Visualization")
    print("="*80)

    # Determine which image to use for display/visualization
    if args.display_image is not None:
        # Load image from provided path
        if not os.path.exists(args.display_image):
            raise FileNotFoundError(f"Display image not found: {args.display_image}")

        print(f"Loading display image from: {args.display_image}")
        display_raw_image = Image.open(args.display_image)
        display_input_tensor = preprocess_images(
            [display_raw_image], args.model, config, weights,
            framework=args.framework
        )
        if args.framework == "torch":
            display_input_tensor = display_input_tensor.to(device)
    else:
        # Use first image from the loaded dataset
        print("No display image specified, using first image from dataset")
        display_raw_image = raw_images[0]
        display_input_tensor = input_tensor[0:1]

    print(f"Display image shape: {display_input_tensor.shape}")

    print("\n" + "="*80)
    print("6. Displaying Boxes for Display Image")
    print("="*80)

    results = latent_extractor(display_input_tensor)
    box_to_display = results[0].filter(
        class_id=classes_names.index(args.class_name),
        confidence=config["confidence"]
    )

    if args.model == "yolox":
        # Show the same padded canvas the model saw, in RGB.
        rgb = display_input_tensor[0].cpu().flip(0).permute(1, 2, 0)
        display_image = Image.fromarray(rgb.to(torch.uint8).numpy())
    else:
        display_image = (
            display_raw_image.resize(config["image_size"])
            if config["image_size"] else display_raw_image
        )

    _fig = plot_image_detections(
        display_image, box_to_display,
        classes_names, label_to_color
    )

    output_path = os.path.join(output_dir, "02_display_image_boxes.png")
    plt.savefig(output_path)
    print(f"Saved: {output_path}")
    plt.close()

    # Early exit if only detection visualization is requested
    if args.detect_only:
        print("\n" + "="*80)
        print("DETECT-ONLY MODE: Skipping CRAFT analysis")
        print("="*80)
        print(f"Detection outputs saved to: {output_dir}")
        return

    print("\n" + "="*80)
    print("7. Initializing and Running CRAFT on All Images")
    print("="*80)

    factorizer = create_factorizer(nmf_type, args.num_concepts, device)

    # Select appropriate CRAFT class based on framework
    if args.framework == "tf":
        craft = CraftTf(latent_extractor=latent_extractor,
                        number_of_concepts=args.num_concepts,
                        factorizer=factorizer)
    else:
        craft = CraftTorch(latent_extractor=latent_extractor,
                           number_of_concepts=args.num_concepts,
                           device=str(device),
                           factorizer=factorizer)
    craft.fit(input_tensor)
    print("CRAFT fitting completed")

    def plot_inputs(images):
        if args.model == "yolox":
            # Compute activations on BGR input, but show RGB in the overlays.
            return images.cpu().flip(1) / 255.0, {"coeffs_u": craft.transform(images)}
        return images, {}

    display_plots, display_kwargs = plot_inputs(display_input_tensor)
    dataset_plots, dataset_kwargs = plot_inputs(input_tensor)

    if args.model == "yolox":
        display_kwargs["coeffs_u"] = mask_yolox_padding(
            display_kwargs["coeffs_u"], [display_raw_image], config["image_size"]
        )
        dataset_kwargs["coeffs_u"] = mask_yolox_padding(
            dataset_kwargs["coeffs_u"], raw_images, config["image_size"]
        )

    print("\n" + "="*80)
    print("8. Displaying Concepts")
    print("="*80)

    _fig = craft.display_images_per_concept(
        display_plots, order=None,
        filter_percentile=80, clip_percentile=5, **display_kwargs
    )

    output_path = os.path.join(output_dir, "03_concepts_unordered.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

    # Display top images per concept
    _fig = craft.display_top_images_per_concept(
        dataset_plots,
        topk=5,
        filter_percentile=80,
        clip_percentile=5,
        order=None, **dataset_kwargs
    )
    output_path = os.path.join(output_dir, "03b_top_images_per_concept_unordered.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

    # if the parameter --skip-importance is set, exit before importance estimation
    if args.skip_importance:
        print("\n" + "="*80)
        print("SKIP-IMPORTANCE MODE: Skipping importance estimation")
        print("="*80)
        print(f"CRAFT outputs saved to: {output_dir}")
        return

    print("\n" + "="*80)
    print(f"9. Ranking Concepts by Importance for '{args.class_name}' class")
    print("="*80)

    operator = xplique.Tasks.OBJECT_DETECTION
    class_id = classes_names.index(f"{args.class_name}")

    # Evaluate with Gradient Input
    # Use only display image if local_importance is set
    if args.local_importance:
        print("Using only display image for importance estimation (local importance mode)")
        importance_tensor = display_input_tensor
    else:
        num_images_gi = min(args.num_images_gradient_input, len(input_tensor))
        importance_tensor = input_tensor[:num_images_gi]

    importances_gi = craft.estimate_importance(importance_tensor, operator, class_id,
                                               confidence=config["confidence"],
                                               method="gradient_input")
    order_gi = importances_gi.argsort()[::-1]

    print(f"Concept importances (Gradient Input) for '{args.class_name}': {importances_gi}")

    # Display concepts ordered by Gradient Input
    _fig = craft.display_images_per_concept(
        display_plots, order=order_gi,
        filter_percentile=80, clip_percentile=5, **display_kwargs
    )

    output_path = os.path.join(output_dir, "04_concepts_ordered_gi.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

    # Plot importance bars for Gradient Input
    plt.figure(figsize=(10, 6))
    plt.bar(list(range(len(importances_gi))), importances_gi)
    plt.xlabel('Concept ID')
    plt.ylabel('Importance')
    plt.title(f'Concept Importances (Gradient Input) for "{args.class_name}" class')

    output_path = os.path.join(output_dir, "05_importance_bars_gi.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

    print("\n" + "="*80)
    print("10. Displaying Top Images per Concept")
    print("="*80)

    # Use Gradient Input order for top images
    # Generate top images for Gradient Input (still showing all images, but ordered by importance)
    _fig = craft.display_top_images_per_concept(
        dataset_plots,
        topk=5,
        filter_percentile=80,
        clip_percentile=5,
        order=order_gi, **dataset_kwargs
    )

    output_path = os.path.join(output_dir, "06_top_images_per_concept_gi.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

    ### New computing: Prevalence and Reliability    
    from xplique.concepts import PartialExplainer
    from xplique.attributions import GradientInput

    gradient_input_explainer = PartialExplainer(
        explainer_class=GradientInput,
        operator=operator,
        reducer=None,
    )
    explanation = craft.compute_explanation_per_concept(
        images=input_tensor,
        partial_explainer=gradient_input_explainer,
        class_id=class_id,
        confidence=0.3
    )


    # importance
    importances_gradient_input = craft.reduce_to_importance(
        explanation, spatial_reducer="max", aggregation_reducer="mean")
    print(f"\nGradientInput importance scores: {importances_gradient_input}")

    order_gradient_input = importances_gradient_input.argsort()[::-1]
    print(f"GradientInput concept ranking: {order_gradient_input}")

    # Plot importance bars for Gradient Input
    plt.figure(figsize=(10, 6))
    plt.bar(list(range(len(importances_gradient_input))), importances_gradient_input)
    plt.xlabel('Concept ID')
    plt.ylabel('Importance')
    plt.title(f'Concept Importances (Gradient Input) for "{args.class_name}" class')

    output_path = os.path.join(output_dir, "05_importance_bars_gi2.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
    
    # prevalence
    prevalence = craft.reduce_to_prevalence(explanation)
    print(f"\nPrevalence scores: {prevalence}")

    prevalence_order = prevalence.argsort()[::-1]
    print(f"Prevalence concept ranking: {prevalence_order}")

    # Plot prevalence bars
    plt.figure(figsize=(10, 6))
    plt.bar(list(range(len(prevalence))), prevalence)
    plt.xlabel('Concept ID')
    plt.ylabel('Prevalence')
    plt.title(f'Concept Prevalence for "{args.class_name}" class')

    output_path = os.path.join(output_dir, "05_prevalence_bars.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

    
    # reliability
    # Compute per-image accuracy as max IoU between predicted boxes (class_id, conf)
    # and COCO ground-truth boxes for the target class, using xplique's _box_iou.
    #
    # Predicted boxes are in XYXY format, absolute pixel coords in the resized image space.
    # COCO GT boxes are in XYWH format, original image pixel coords → scaled to resized space.
    print("\nComputing per-image IoU accuracy against COCO ground truth...")
    accuracy = []
    class_id = classes_names.index(args.class_name)
    images_size = config["image_size"]

    for i, img_id in enumerate(selected_img_ids):
        img_tensor = input_tensor[i : i + 1]
        with torch.no_grad():
            res = latent_extractor(img_tensor)

        pred_filtered = res[0].filter(class_id=class_id, confidence=config["confidence"])
        pred_boxes_np = pred_filtered.boxes().cpu().numpy()  # XYXY, resized pixel coords

        # Load COCO GT annotations for this image and class
        ann_ids = coco.getAnnIds(imgIds=img_id, catIds=cat_ids, iscrowd=False)
        anns = coco.loadAnns(ann_ids)

        if len(pred_boxes_np) == 0 or len(anns) == 0:
            accuracy.append(0.0)
            continue

        # Convert GT boxes from XYWH (original pixel coords) to XYXY (resized pixel coords)
        img_info = coco.loadImgs(img_id)[0]
        orig_w, orig_h = img_info["width"], img_info["height"]
        if args.model == "yolox":
            # Upstream anchors the resized image at the canvas origin.
            scale = min(images_size[0] / orig_h, images_size[1] / orig_w)
        else:
            scale = np.array([images_size[0] / orig_w, images_size[1] / orig_h,
                              images_size[0] / orig_w, images_size[1] / orig_h])

        gt_xywh = np.array([ann["bbox"] for ann in anns], dtype=np.float32)
        gt_xyxy = NumpyBoxManager.box_xywh_to_xyxy(gt_xywh) * scale

        # Compute pairwise IoU using xplique's _box_iou
        # _box_iou supports broadcasting: pred (N, 1, 4) vs gt (1, M, 4) → (N, M)
        pred_tf = tf.constant(pred_boxes_np[:, None, :], dtype=tf.float32)
        gt_tf = tf.constant(gt_xyxy[None, :, :], dtype=tf.float32)
        iou_matrix = _box_iou(pred_tf, gt_tf)  # (N, M)

        max_iou = float(tf.reduce_max(iou_matrix).numpy())
        accuracy.append(max_iou)

    print(f"Accuracy (max IoU) computed for {len(accuracy)} images")
    print(f"Mean accuracy: {np.mean(accuracy):.4f}")

    reliability = craft.reduce_to_reliability(explanation, accuracy=accuracy)
    print(f"\nReliability scores: {reliability}")

    reliability_order = reliability.argsort()[::-1]
    print(f"Reliability concept ranking: {reliability_order}")

    # Plot reliability bars
    plt.figure(figsize=(10, 6))
    plt.bar(list(range(len(reliability))), reliability)
    plt.xlabel('Concept ID')
    plt.ylabel('Reliability')
    plt.title(f'Concept Reliability for "{args.class_name}" class')

    output_path = os.path.join(output_dir, "05_reliability_bars.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

    ### 


    # Conditionally evaluate with Sobol
    run_sobol = args.num_images_sobol > 0
    if run_sobol:
        print(f"Running Sobol attribution with {args.num_images_sobol} images...")
        importances_sobol = craft.estimate_importance(
            input_tensor[:args.num_images_sobol], operator, class_id,
                                                       confidence=config["confidence"],
                                                       method="sobol")
        order_sobol = importances_sobol.argsort()[::-1]

        print(f"Concept importances (Sobol) for '{args.class_name}': {importances_sobol}")

        # Display concepts ordered by Sobol (if run)
        _fig = craft.display_images_per_concept(
            display_plots, order=order_sobol,
            filter_percentile=80, clip_percentile=5, **display_kwargs
        )

        output_path = os.path.join(output_dir, "07_concepts_ordered_sobol.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()

        # Plot importance bars for Sobol (if run)
        plt.figure(figsize=(10, 6))
        plt.bar(list(range(len(importances_sobol))), importances_sobol)
        plt.xlabel('Concept ID')
        plt.ylabel('Importance')
        plt.title(f'Concept Importances (Sobol) for "{args.class_name}" class')

        output_path = os.path.join(output_dir, "08_importance_bars_sobol.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()

        # Generate top images for Sobol (if run)
        _fig = craft.display_top_images_per_concept(
            dataset_plots,
            topk=5,
            filter_percentile=80,
            clip_percentile=5,
            order=order_sobol, **dataset_kwargs
        )

        output_path = os.path.join(output_dir, "09_top_images_per_concept_sobol.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()
    else:
        print("Skipping Sobol attribution (num_images_sobol=0)")

    print("\n" + "="*80)
    print("10. Feature Visualization")
    print("="*80)

    if args.skip_feature_viz:
        print("Skipping feature visualization (--skip-feature-viz flag set)")
    else:
        import gc
        # Move input_tensor to CPU to free VRAM — it is not needed for feature viz
        input_tensor = input_tensor.cpu()
        torch.cuda.empty_cache()
        gc.collect()
        print(f"GPU memory after cache clear: {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated")

        model_input_size = config["image_size"][0]
        nb_top_concepts = args.feature_viz_nb_top_concepts

        # Feature viz for Gradient Input
        plot_concepts_feature_viz(
            craft, input_tensor, order_gi[:nb_top_concepts],
            device, model_input_size, output_dir,
            suffix="gi", file_number=10,
            crops_per_iteration=args.feature_viz_crops_per_iteration,
            total_steps=args.feature_viz_total_steps,
            model_name=args.model,
        )

        # Feature viz for Sobol (if run)
        if run_sobol:
            plot_concepts_feature_viz(
                craft, input_tensor, order_sobol[:nb_top_concepts],
                device, model_input_size, output_dir,
                suffix="sobol", file_number=11,
                crops_per_iteration=args.feature_viz_crops_per_iteration,
                total_steps=args.feature_viz_total_steps,
                model_name=args.model,
            )

    print("\n" + "="*80)
    print("All outputs saved to:", output_dir)
    print("="*80)


def main():
    run_craft(parse_args())


if __name__ == "__main__":
    main()

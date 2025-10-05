import json
import argparse
import os
import torch
torch.cuda.set_device(0)

# Inputs
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--modification_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--remove_blend_step", type=int, default=15)
    parser.add_argument("--insert_mtSampler_step", type=int, default=10)
    parser.add_argument("--insert_attnMod_step", type=int, default=15)
    parser.add_argument("--num_samples", type=int, default=5)
    args = parser.parse_args()
    return args
args = parse_args()

image_path = args.image_path
modification_path = args.modification_path
out_dir = args.out_dir

# Outputs
scene_graph_dir = os.path.join(out_dir, "scene_graph")
mask_output_dir = os.path.join(out_dir, "preprocessed")
model_save_dir = os.path.join(out_dir, "save_model")
llm_edit_dir = os.path.join(out_dir, "edit_jsons")
edit_image_dir = os.path.join(out_dir, "edit_images")
for dir in [scene_graph_dir, mask_output_dir, model_save_dir, llm_edit_dir, edit_image_dir]:
    os.makedirs(dir,exist_ok=True)
basic_scene_graph_path = os.path.join(scene_graph_dir, "sg_dict.json")
update_scene_graph_path = os.path.join(scene_graph_dir, "sg_dict_updated.json")

from PIL import Image
input_image = Image.open(image_path).convert('RGB')
#Save as input.png in RGB format
input_image = input_image.resize((256, 256))
input_image.save(image_path)

# # 1. Scene Graph Construction: 
# from components.query_scene_graph import construct_basic_SG
# sg_dict = construct_basic_SG(image_path, show_chats=True)
# with open(basic_scene_graph_path, 'w') as f:
#     json.dump(sg_dict, f, indent=4)


# 2. Node Attribute Extraction:  
# a) construct masks
# from utils.Segment.seg_utils import construct_node_masks
# construct_node_masks(image_path, basic_scene_graph_path, mask_output_dir)

# # # b) construct descs
# from components.query_scene_graph import construct_node_desc
# annotated_sg_dict = construct_node_desc(image_path, basic_scene_graph_path)
# with open(update_scene_graph_path, 'w') as f:
#     json.dump(annotated_sg_dict, f, indent=4)

# # c) concept learning
from components.train_model import concept_learning
concept_learning(mask_output_dir, update_scene_graph_path, model_save_dir)



# # d) reference concept learning for hat
# from PIL import Image, ImageDraw

# # Create reference training directory
# ref_training_dir = os.path.join(out_dir, "hat_reference_training")
# os.makedirs(ref_training_dir, exist_ok=True)

# # Check if hat.png exists in inputs
# hat_reference_path = os.path.join(os.path.dirname(image_path), "hat.png")
# if os.path.exists(hat_reference_path):
#     print("Learning hat concept from reference image...")
    
#     # Load hat image and convert to RGB (remove alpha channel)
#     hat_image = Image.open(hat_reference_path).convert('RGB')
#     #Save as input.png in RGB format
#     hat_image = hat_image.resize((512, 512))
#     rgb_hat_path = os.path.join(ref_training_dir, "input.png")
#     hat_image.save(rgb_hat_path)

    
#     # Create scene graph for hat image (single object)
#     hat_sg_dict = {
#         "objects": ["hat"],
#         "tuples": [],
#         "bboxes": {"hat": [0.0, 0.0, 1.0, 1.0]}  # Full image bbox
#     }
    
#     hat_sg_path = os.path.join(ref_training_dir, "hat_sg.json")
#     with open(hat_sg_path, 'w') as f:
#         json.dump(hat_sg_dict, f, indent=4)
    
#     # Use construct_node_masks to create proper hat mask
#     from utils.Segment.seg_utils import construct_node_masks
#     construct_node_masks(rgb_hat_path, hat_sg_path, ref_training_dir)
#     hat_mask_path = os.path.join(ref_training_dir, "hat_mask.png")
#     hat_mask = Image.open(hat_mask_path)
#     hat_mask.save(hat_mask_path)

    
#     # Create concept JSON for hat reference
#     hat_concept_json = {
#         "objects": ["hat"],
#         "alias": ["<hat_ref>"],
#         "desc": ["A photo of <asset0>. the specific hat from reference image"]
#     }
    
#     hat_json_path = os.path.join(ref_training_dir, "concept.json")
#     with open(hat_json_path, 'w') as f:
#         json.dump(hat_concept_json, f, indent=4)
    
#     # Train the hat reference concept
#     from components.train_model import concept_learning
#     concept_learning(ref_training_dir, hat_json_path, model_save_dir)
    
#     # Update modification file to use hat reference token
#     with open(modification_path, 'r') as f:
#         original_modification = f.read().strip()

#     # Replace 'hat' with '<hat_ref>' in modification
#     updated_modification = original_modification.replace('hat', '<hat_ref>')

#     # Save updated modification
#     updated_modification_path = os.path.join(out_dir, "modification_with_hat_ref.txt")
#     with open(updated_modification_path, 'w') as f:
#         f.write(updated_modification)
        
#     # Use updated modification path
#     modification_path = updated_modification_path

#     print(f"Hat concept learned! Updated modification: '{original_modification}' -> '{updated_modification}'")
# else:
#     print("hat.png not found in inputs folder, skipping reference learning")

# 3. Editing Control:
from components.query_edits import construct_edits
construct_edits(update_scene_graph_path, modification_path, llm_edit_dir)


# 4. Attention-modulated Object Removal and Insertion
from components.run_edits import execute_edits
execute_edits(args, model_save_dir, mask_output_dir, llm_edit_dir, edit_image_dir)
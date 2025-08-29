"""
ULIP2 Encoder for 3D Model Retrieval

This module provides functionality to encode 3D models (.obj files or point clouds) 
and text descriptions using ULIP2 for similarity-based retrieval.

Usage examples:
1. Encode a single OBJ file (saves embedding next to the file):
   python ulip2_encoder.py --obj_file model.obj

2. Encode a single OBJ file to specific directory:
   python ulip2_encoder.py --obj_file model.obj --output_dir embeddings/

3. Encode all OBJ files in a directory (saves embeddings next to original files):
   python ulip2_encoder.py --obj_dir models/

4. Encode all OBJ files in a directory to specific output directory:
   python ulip2_encoder.py --obj_dir models/ --output_dir embeddings/

5. Encode text description:
   python ulip2_encoder.py --text "a red chair"

6. Compare 3D model with text:
   python ulip2_encoder.py --obj_file model.obj --text "a chair" --compare

7. Compare two OBJ files:
   python ulip2_encoder.py --compare_obj model1.obj model2.obj

8. Compare two 3D files (any supported format):
   python ulip2_encoder.py --compare_3d model1.obj model2.ply

9. Compare two OBJ files and save embeddings:
   python ulip2_encoder.py --compare_obj model1.obj model2.obj --output_dir embeddings/
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import open3d as o3d
import json
from tqdm import tqdm
from collections import OrderedDict
import hashlib
import random

# Add parent directory to Python path to access ULIP modules (when run from parent dir)
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
sys.path.append(parent_dir)

# Import ULIP2 components
from utils.tokenizer import SimpleTokenizer
import models.ULIP_models as models
from utils import utils
from data.dataset_3d import pc_normalize


class OBJProcessor:
    """Handles processing of OBJ files to point clouds."""
    
    def __init__(self, num_points: int = 10000, random_seed: int = 42):
        self.num_points = num_points
        self.random_seed = random_seed
        # Set random seed for numpy operations
        np.random.seed(random_seed)
    
    def _deterministic_sample(self, points: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
        """
        Deterministic sampling based on point coordinates and seed.
        This avoids randomness by using the hash of coordinates.
        """
        if len(points) <= n_samples:
            return points
        
        # Create deterministic indices based on point coordinates and seed
        # Hash each point's coordinates combined with the seed
        point_hashes = []
        for i, point in enumerate(points):
            # Create a hash from coordinates + seed + index
            coord_str = f"{point[0]:.6f},{point[1]:.6f},{point[2]:.6f},{seed},{i}"
            hash_val = int(hashlib.md5(coord_str.encode()).hexdigest()[:8], 16)
            point_hashes.append((hash_val, i))
        
        # Sort by hash and take the first n_samples
        point_hashes.sort()
        selected_indices = [idx for _, idx in point_hashes[:n_samples]]
        selected_indices.sort()  # Sort indices for additional determinism
        
        return points[selected_indices]
    
    def load_obj_to_pointcloud(self, obj_path: str) -> np.ndarray:
        """
        Load an OBJ file and convert it to a point cloud.
        
        Args:
            obj_path: Path to the OBJ file
            
        Returns:
            Point cloud as numpy array of shape (N, 3) or (N, 6) if colors available
        """
        try:
            # Load mesh using Open3D
            mesh = o3d.io.read_triangle_mesh(obj_path)
            
            if len(mesh.vertices) == 0:
                raise ValueError(f"No vertices found in {obj_path}")
            
            # Sample points from the mesh surface
            if len(mesh.triangles) > 0:
                # Use vertices-based sampling for better determinism
                vertices = np.asarray(mesh.vertices)
                if len(vertices) >= self.num_points:
                    # Use deterministic hash-based sampling
                    points = self._deterministic_sample(vertices, self.num_points, self.random_seed)
                else:
                    # If not enough vertices, try mesh sampling with deterministic post-processing
                    try:
                        # Use a larger sample size for better coverage
                        sample_size = max(self.num_points * 3, 30000)
                        point_cloud_temp = mesh.sample_points_uniformly(number_of_points=sample_size, use_triangle_normal=False)
                        sampled_points = np.asarray(point_cloud_temp.points)
                        
                        if len(sampled_points) >= self.num_points:
                            # Apply deterministic sampling to the mesh-sampled points
                            points = self._deterministic_sample(sampled_points, self.num_points, self.random_seed)
                        else:
                            # Fallback: combine vertices and sampled points
                            all_points = np.vstack([vertices, sampled_points]) if len(sampled_points) > 0 else vertices
                            if len(all_points) >= self.num_points:
                                points = self._deterministic_sample(all_points, self.num_points, self.random_seed)
                            else:
                                # Pad with repeated points
                                repeat_factor = (self.num_points // len(all_points)) + 1
                                points = np.tile(all_points, (repeat_factor, 1))[:self.num_points]
                    except:
                        # Fallback to vertices only
                        if len(vertices) > 0:
                            repeat_factor = (self.num_points // len(vertices)) + 1
                            points = np.tile(vertices, (repeat_factor, 1))[:self.num_points]
                        else:
                            # Last resort: create a default point cloud
                            points = np.zeros((self.num_points, 3))
                
                point_cloud = o3d.geometry.PointCloud()
                point_cloud.points = o3d.utility.Vector3dVector(points)
            else:
                # If no faces, just use vertices
                vertices = np.asarray(mesh.vertices)
                if len(vertices) >= self.num_points:
                    # Use deterministic hash-based sampling
                    points = self._deterministic_sample(vertices, self.num_points, self.random_seed)
                    point_cloud = o3d.geometry.PointCloud()
                    point_cloud.points = o3d.utility.Vector3dVector(points)
                else:
                    # Upsample by repeating points
                    repeat_factor = (self.num_points // len(vertices)) + 1
                    vertices_repeated = np.tile(vertices, (repeat_factor, 1))[:self.num_points]
                    point_cloud = o3d.geometry.PointCloud()
                    point_cloud.points = o3d.utility.Vector3dVector(vertices_repeated)
            
            # Convert to numpy array
            points = np.asarray(point_cloud.points)
            
            # Add colors if available
            if len(mesh.vertex_colors) > 0:
                colors = np.asarray(point_cloud.colors) if len(point_cloud.colors) > 0 else np.asarray(mesh.vertex_colors)[:len(points)]
                if len(colors) == len(points):
                    points = np.concatenate([points, colors], axis=1)
            
            # Normalize point cloud
            points[:, :3] = pc_normalize(points[:, :3])
            
            return points
            
        except Exception as e:
            print(f"Error loading {obj_path}: {str(e)}")
            # Return a deterministic default point cloud if loading fails
            # Use seed to generate deterministic coordinates
            np.random.seed(self.random_seed)
            default_points = np.random.randn(self.num_points, 3) * 0.1
            default_points = pc_normalize(default_points)
            # Add dummy RGB channels (0.5, 0.5, 0.5) for gray
            dummy_rgb = np.full((self.num_points, 3), 0.5)
            default_points = np.concatenate([default_points, dummy_rgb], axis=1)
            return default_points
    
    def load_pointcloud_file(self, pc_path: str) -> np.ndarray:
        """
        Load a point cloud from various formats (.ply, .pcd, .txt, .npy).
        
        Args:
            pc_path: Path to the point cloud file
            
        Returns:
            Point cloud as numpy array
        """
        ext = Path(pc_path).suffix.lower()
        
        try:
            if ext in ['.ply', '.pcd']:
                pcd = o3d.io.read_point_cloud(pc_path)
                points = np.asarray(pcd.points)
                if len(pcd.colors) > 0:
                    colors = np.asarray(pcd.colors)
                    points = np.concatenate([points, colors], axis=1)
                    
            elif ext == '.npy':
                points = np.load(pc_path)
                
            elif ext == '.txt':
                points = np.loadtxt(pc_path)
                
            else:
                raise ValueError(f"Unsupported point cloud format: {ext}")
            
            # Ensure we have the right number of points
            if len(points) > self.num_points:
                # Use deterministic hash-based sampling instead of random
                points = self._deterministic_sample(points, self.num_points, self.random_seed)
            elif len(points) < self.num_points:
                # Upsample by repeating points
                repeat_factor = (self.num_points // len(points)) + 1
                points = np.tile(points, (repeat_factor, 1))[:self.num_points]
            
            # Normalize XYZ coordinates
            points[:, :3] = pc_normalize(points[:, :3])
            
            return points
            
        except Exception as e:
            print(f"Error loading point cloud {pc_path}: {str(e)}")
            # Return deterministic default point cloud
            np.random.seed(self.random_seed)
            default_points = np.random.randn(self.num_points, 3) * 0.1
            default_points = pc_normalize(default_points)
            # Add dummy RGB channels (0.5, 0.5, 0.5) for gray
            dummy_rgb = np.full((self.num_points, 3), 0.5)
            default_points = np.concatenate([default_points, dummy_rgb], axis=1)
            return default_points


class ULIP2Encoder:
    """ULIP2-based encoder for 3D models and text."""
    
    def __init__(self, model_path: str, device: str = 'cuda', num_points: int = 10000, random_seed: int = 42):
        """
        Initialize the ULIP2 encoder.
        
        Args:
            model_path: Path to the pretrained ULIP2 model
            device: Device to run the model on ('cuda' or 'cpu')
            num_points: Number of points to sample from 3D models
            random_seed: Random seed for deterministic behavior
        """
        self.device = device
        self.num_points = num_points
        self.random_seed = random_seed
        
        # Set random seeds for deterministic behavior
        self._set_random_seeds(random_seed)
        
        self.obj_processor = OBJProcessor(num_points, random_seed)
        self.tokenizer = SimpleTokenizer()
        
        # Load the model
        self.model = self._load_model(model_path)
        self.model.eval()
    
    def _set_random_seeds(self, seed: int):
        """Set random seeds for all libraries to ensure deterministic behavior."""
        import random
        import os
        
        # Set Python random seed
        random.seed(seed)
        
        # Set NumPy random seed
        np.random.seed(seed)
        
        # Set PyTorch random seeds
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # Set PyTorch to deterministic mode
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        
        # Set additional environment variables for determinism
        os.environ['PYTHONHASHSEED'] = str(seed)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        
    def _load_model(self, model_path: str):
        """Load the ULIP2 model from checkpoint."""
        print(f"Loading ULIP2 model from {model_path}")
        
        # Create dummy args for model initialization
        args = argparse.Namespace()
        args.evaluate_3d_ulip2 = True
        args.npoints = self.num_points
        
        # Load checkpoint
        ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
        state_dict = OrderedDict()
        for k, v in ckpt['state_dict'].items():
            state_dict[k.replace('module.', '')] = v
        
        # Initialize model
        model = getattr(models, 'ULIP2_PointBERT_Colored')(args=args)
        model.to(self.device)
        model.load_state_dict(state_dict, strict=False)
        
        print("ULIP2 model loaded successfully")
        return model
    
    def encode_pointcloud(self, points: np.ndarray) -> np.ndarray:
        """
        Encode a point cloud to embedding vector.
        
        Args:
            points: Point cloud as numpy array of shape (N, 3) or (N, 6)
            
        Returns:
            Embedding vector as numpy array
        """
        # Reset random seeds before encoding for deterministic behavior
        self._set_random_seeds(self.random_seed)
        
        # Ensure correct shape and type
        if points.shape[1] < 3:
            raise ValueError("Point cloud must have at least 3 coordinates (XYZ)")
        
        # Take only first 3 or 6 dimensions (XYZ or XYZRGB)
        if points.shape[1] >= 6:
            points = points[:, :6]  # XYZRGB
        else:
            # XYZ only - add dummy RGB channels (0.5, 0.5, 0.5) for gray
            points_xyz = points[:, :3]
            dummy_rgb = np.full((points_xyz.shape[0], 3), 0.5, dtype=points_xyz.dtype)
            points = np.concatenate([points_xyz, dummy_rgb], axis=1)
        
        # Convert to tensor
        pc_tensor = torch.from_numpy(points).float().unsqueeze(0).to(self.device)
        
        # Reset seeds again right before inference
        self._set_random_seeds(self.random_seed)
        
        with torch.no_grad():
            # Encode point cloud
            pc_embed = self.model.encode_pc(pc_tensor)
            pc_embed = F.normalize(pc_embed, dim=-1)
            
        return pc_embed.cpu().numpy()
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode text to embedding vector.
        
        Args:
            text: Text description
            
        Returns:
            Embedding vector as numpy array
        """
        # Tokenize text
        text_tokens = self.tokenizer([text]).to(self.device)
        
        # Ensure correct tensor shape - add batch dimension if needed
        if len(text_tokens.shape) < 2:
            text_tokens = text_tokens[None, ...]
        
        with torch.no_grad():
            # Encode text
            text_embed = self.model.encode_text(text_tokens)
            text_embed = F.normalize(text_embed, dim=-1)
            
        return text_embed.cpu().numpy()
    
    def encode_obj_file(self, obj_path: str) -> np.ndarray:
        """
        Encode an OBJ file to embedding vector.
        
        Args:
            obj_path: Path to the OBJ file
            
        Returns:
            Embedding vector as numpy array
        """
        # Reset random seeds before processing for deterministic behavior
        self._set_random_seeds(self.random_seed)
        self.obj_processor = OBJProcessor(self.num_points, self.random_seed)
        
        points = self.obj_processor.load_obj_to_pointcloud(obj_path)
        return self.encode_pointcloud(points)
    
    def encode_pointcloud_file(self, pc_path: str) -> np.ndarray:
        """
        Encode a point cloud file to embedding vector.
        
        Args:
            pc_path: Path to the point cloud file
            
        Returns:
            Embedding vector as numpy array
        """
        # Reset random seeds before processing for deterministic behavior
        self._set_random_seeds(self.random_seed)
        self.obj_processor = OBJProcessor(self.num_points, self.random_seed)
        
        points = self.obj_processor.load_pointcloud_file(pc_path)
        return self.encode_pointcloud(points)
    
    def compute_similarity(self, embed1: np.ndarray, embed2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embed1: First embedding vector
            embed2: Second embedding vector
            
        Returns:
            Cosine similarity score
        """
        embed1_norm = embed1 / np.linalg.norm(embed1)
        embed2_norm = embed2 / np.linalg.norm(embed2)
        return float(np.dot(embed1_norm.flatten(), embed2_norm.flatten()))
    
    def compare_obj_files(self, obj_path1: str, obj_path2: str) -> Dict[str, Union[float, np.ndarray]]:
        """
        Compare two OBJ files by computing their embeddings and similarity.
        
        Args:
            obj_path1: Path to the first OBJ file
            obj_path2: Path to the second OBJ file
            
        Returns:
            Dictionary containing similarity score and embeddings
        """
        print(f"Comparing {obj_path1} with {obj_path2}")
        
        # Encode both OBJ files
        embed1 = self.encode_obj_file(obj_path1)
        embed2 = self.encode_obj_file(obj_path2)
        
        # Compute similarity
        similarity = self.compute_similarity(embed1, embed2)
        
        return {
            'similarity': similarity,
            'embedding1': embed1,
            'embedding2': embed2,
            'file1': obj_path1,
            'file2': obj_path2
        }
    
    def compare_3d_files(self, file_path1: str, file_path2: str) -> Dict[str, Union[float, np.ndarray]]:
        """
        Compare two 3D files (OBJ, PLY, PCD, etc.) by computing their embeddings and similarity.
        
        Args:
            file_path1: Path to the first 3D file
            file_path2: Path to the second 3D file
            
        Returns:
            Dictionary containing similarity score and embeddings
        """
        print(f"Comparing {file_path1} with {file_path2}")
        
        # Determine encoding method for each file based on extension
        ext1 = Path(file_path1).suffix.lower()
        ext2 = Path(file_path2).suffix.lower()
        
        # Encode first file
        if ext1 == '.obj':
            embed1 = self.encode_obj_file(file_path1)
        else:
            embed1 = self.encode_pointcloud_file(file_path1)
            
        # Encode second file
        if ext2 == '.obj':
            embed2 = self.encode_obj_file(file_path2)
        else:
            embed2 = self.encode_pointcloud_file(file_path2)
        
        # Compute similarity
        similarity = self.compute_similarity(embed1, embed2)
        
        return {
            'similarity': similarity,
            'embedding1': embed1,
            'embedding2': embed2,
            'file1': file_path1,
            'file2': file_path2
        }





def encode_directory(encoder: ULIP2Encoder, input_dir: str, output_dir: str, 
                    file_extensions: List[str] = ['.obj', '.ply', '.pcd', '.npy', '.txt']):
    """
    Encode all 3D files in a directory.
    
    Args:
        encoder: ULIP2Encoder instance
        input_dir: Directory containing 3D files
        output_dir: Directory to save embeddings
        file_extensions: List of file extensions to process
    """
    if output_dir != input_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # Find all 3D files
    files = []
    for ext in file_extensions:
        files.extend(Path(input_dir).glob(f"**/*{ext}"))
    
    print(f"Found {len(files)} 3D files to encode")
    
    # Encode each file
    for file_path in tqdm(files, desc="Encoding 3D files"):
        try:
            # Determine encoding method based on extension
            if file_path.suffix.lower() == '.obj':
                embedding = encoder.encode_obj_file(str(file_path))
            else:
                embedding = encoder.encode_pointcloud_file(str(file_path))
            
            # Save embedding
            if output_dir == input_dir:
                # Save next to the original file
                output_path = file_path.parent / f"{file_path.stem}_embedding.npy"
            else:
                # Save in output directory with same structure
                relative_path = file_path.relative_to(input_dir)
                output_path = Path(output_dir) / f"{relative_path.stem}.npy"
            
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(output_path, embedding)
            
        except Exception as e:
            print(f"Error encoding {file_path}: {str(e)}")





def main():
    parser = argparse.ArgumentParser(description="ULIP2 3D Model and Text Encoder")
    
    # Model arguments
    parser.add_argument('--model_path', type=str, 
                       default='ulip_models/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt',
                       help='Path to ULIP2 pretrained model')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'],
                       help='Device to use for inference')
    parser.add_argument('--num_points', type=int, default=10000,
                       help='Number of points to sample from 3D models')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for deterministic behavior')
    
    # Input arguments
    parser.add_argument('--obj_file', type=str, help='Single OBJ file to encode')
    parser.add_argument('--obj_dir', type=str, help='Directory containing OBJ/3D files')
    parser.add_argument('--pc_file', type=str, help='Single point cloud file to encode')
    parser.add_argument('--text', type=str, help='Text description to encode')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Directory to save embeddings (default: save next to input file)')
    parser.add_argument('--output_file', type=str, help='Specific output file for single embedding')
    
    # Comparison arguments
    parser.add_argument('--compare', action='store_true',
                       help='Compare 3D model with text description')
    parser.add_argument('--compare_obj', nargs=2, metavar=('FILE1', 'FILE2'),
                       help='Compare two OBJ files and return similarity score')
    parser.add_argument('--compare_3d', nargs=2, metavar=('FILE1', 'FILE2'),
                       help='Compare two 3D files (OBJ, PLY, PCD, etc.) and return similarity score')
    
    args = parser.parse_args()
    
    # Initialize encoder
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found at {args.model_path}")
        print("Please download the ULIP2 model or specify the correct path")
        return
    
    encoder = ULIP2Encoder(args.model_path, args.device, args.num_points, args.random_seed)
    
    # Handle different modes
    if args.compare_obj:
        # Compare two OBJ files
        obj_path1, obj_path2 = args.compare_obj
        if not os.path.exists(obj_path1):
            print(f"Error: First OBJ file not found: {obj_path1}")
            return
        if not os.path.exists(obj_path2):
            print(f"Error: Second OBJ file not found: {obj_path2}")
            return
        
        result = encoder.compare_obj_files(obj_path1, obj_path2)
        print(f"Similarity between '{obj_path1}' and '{obj_path2}': {result['similarity']:.4f}")
        
        # Optionally save embeddings if output directory is specified
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            embed1_path = os.path.join(args.output_dir, f"{Path(obj_path1).stem}_embedding.npy")
            embed2_path = os.path.join(args.output_dir, f"{Path(obj_path2).stem}_embedding.npy")
            np.save(embed1_path, result['embedding1'])
            np.save(embed2_path, result['embedding2'])
            print(f"Embeddings saved to {args.output_dir}")
        
    elif args.compare_3d:
        # Compare two 3D files (any supported format)
        file_path1, file_path2 = args.compare_3d
        if not os.path.exists(file_path1):
            print(f"Error: First 3D file not found: {file_path1}")
            return
        if not os.path.exists(file_path2):
            print(f"Error: Second 3D file not found: {file_path2}")
            return
        
        result = encoder.compare_3d_files(file_path1, file_path2)
        print(f"Similarity between '{file_path1}' and '{file_path2}': {result['similarity']:.4f}")
        
        # Optionally save embeddings if output directory is specified
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            embed1_path = os.path.join(args.output_dir, f"{Path(file_path1).stem}_embedding.npy")
            embed2_path = os.path.join(args.output_dir, f"{Path(file_path2).stem}_embedding.npy")
            np.save(embed1_path, result['embedding1'])
            np.save(embed2_path, result['embedding2'])
            print(f"Embeddings saved to {args.output_dir}")
        
    elif args.compare:
        if not args.text or not (args.obj_file or args.pc_file):
            print("Error: --compare requires both --text and (--obj_file or --pc_file)")
            return
        
        # Encode text
        text_embed = encoder.encode_text(args.text)
        
        # Encode 3D model
        if args.obj_file:
            model_embed = encoder.encode_obj_file(args.obj_file)
            model_path = args.obj_file
        else:
            model_embed = encoder.encode_pointcloud_file(args.pc_file)
            model_path = args.pc_file
        
        # Compute similarity
        similarity = encoder.compute_similarity(text_embed, model_embed)
        print(f"Similarity between '{args.text}' and '{model_path}': {similarity:.4f}")
        
    elif args.obj_dir:
        # Encode directory
        if args.output_dir:
            encode_directory(encoder, args.obj_dir, args.output_dir)
            print(f"Encoded all files in {args.obj_dir}, saved to {args.output_dir}")
        else:
            # Save embeddings next to original files
            encode_directory(encoder, args.obj_dir, args.obj_dir)
            print(f"Encoded all files in {args.obj_dir}, saved embeddings next to original files")
        
    elif args.obj_file:
        # Encode single OBJ file
        embedding = encoder.encode_obj_file(args.obj_file)
        
        if args.output_file:
            output_path = args.output_file
        else:
            filename = Path(args.obj_file).stem
            if args.output_dir:
                os.makedirs(args.output_dir, exist_ok=True)
                output_path = os.path.join(args.output_dir, f"{filename}_embedding.npy")
            else:
                # Save next to the input file
                input_dir = os.path.dirname(args.obj_file)
                output_path = os.path.join(input_dir, f"{filename}_embedding.npy")
        
        np.save(output_path, embedding)
        print(f"Embedding saved to {output_path}")
        print(f"Embedding shape: {embedding.shape}")
        
    elif args.pc_file:
        # Encode single point cloud file
        embedding = encoder.encode_pointcloud_file(args.pc_file)
        
        if args.output_file:
            output_path = args.output_file
        else:
            filename = Path(args.pc_file).stem
            if args.output_dir:
                os.makedirs(args.output_dir, exist_ok=True)
                output_path = os.path.join(args.output_dir, f"{filename}_embedding.npy")
            else:
                # Save next to the input file
                input_dir = os.path.dirname(args.pc_file)
                output_path = os.path.join(input_dir, f"{filename}_embedding.npy")
        
        np.save(output_path, embedding)
        print(f"Embedding saved to {output_path}")
        print(f"Embedding shape: {embedding.shape}")
        
    elif args.text:
        # Encode text
        embedding = encoder.encode_text(args.text)
        
        if args.output_file:
            output_path = args.output_file
        else:
            # Create safe filename from text
            safe_filename = "".join(c for c in args.text if c.isalnum() or c in (' ', '-', '_')).rstrip()
            safe_filename = safe_filename.replace(' ', '_')[:50]  # Limit length
            
            if args.output_dir:
                os.makedirs(args.output_dir, exist_ok=True)
                output_path = os.path.join(args.output_dir, f"{safe_filename}_text_embedding.npy")
            else:
                # Save in current directory
                output_path = f"{safe_filename}_text_embedding.npy"
        
        np.save(output_path, embedding)
        print(f"Text embedding saved to {output_path}")
        print(f"Embedding shape: {embedding.shape}")
        
    else:
        print("Error: Must specify input (--obj_file, --obj_dir, --pc_file, or --text)")
        parser.print_help()


if __name__ == "__main__":
    main()

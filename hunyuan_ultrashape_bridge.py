# ==============================================================================
# HUNYUAN to UltraShape Bridge Node
# Version: 1.1.0
# Date: 2026-01-08
# Author: RETHINK Studios
# 
# Passes mesh data directly in memory without file I/O
# 
# Changelog:
# v1.1.0 (2026-01-08) - Device selector feature
#   - Added device parameter: "auto" (default), "cuda", or "cpu"
#   - Allows manual selection for VRAM-constrained systems
#   - Auto mode matches model device or uses CUDA if available
#   - Useful for switching between laptop (16GB) and workstation (24GB)
# v1.0.5 (2026-01-08) - Fix tensor device mismatch
#   - Ensured voxel_idx tensor is moved to model.device (CUDA)
#   - Fixed "Expected all tensors to be on the same device" error
# v1.0.4 (2026-01-08) - Fix voxelize_from_point return value unpacking
#   - Fixed tuple unpacking: voxelize_from_point returns (_, voxel_idx)
# v1.0.3 (2026-01-08) - API compatibility fix
#   - Fixed voxelize_from_point call: use 'resolution' param instead of 'res'
#   - Fixed parameter order: (pc, token_num, resolution) not (pc, res, K)
# v1.0.2 (2026-01-08) - Windows file locking fix
#   - Fixed PermissionError on Windows when cleaning up temp files
#   - Added retry logic with delays for file cleanup
#   - Properly close file handles before writing
#   - Added graceful fallback if cleanup fails
# v1.0.1 (2026-01-08) - Bugfix for batched mesh data
#   - Fixed IndexError with ComfyUI MESH wrapper batched format
#   - Added validation for face indices vs vertex count
#   - Added debug logging for mesh data shapes and ranges
#   - Disabled trimesh auto-processing to prevent index errors
# v1.0.0 (2026-01-08) - Initial release
#   - Support for dict-based mesh data
#   - Support for trimesh objects
#   - Support for ComfyUI MESH wrapper class (comfy_api.latest._util.geometry_types.MESH)
#   - Memory-efficient bridge without file system I/O
#   - Path passthrough utility for file-based workflows
# ==============================================================================

__version__ = "1.1.0"
__author__ = "RETHINK Studios"
__date__ = "2026-01-08"

import torch
import numpy as np
import trimesh


class HunyuanToUltraShapeBridge:
    """
    Bridge node to convert HUNYUAN 3D mesh output directly to UltraShape format.
    Eliminates the need to save/load GLB files.
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("ULTRASHAPE_MODEL",),
                "mesh": ("MESH",),  # HUNYUAN mesh output
            },
            "optional": {
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "normalize_scale": ("FLOAT", {"default": 0.99, "min": 0.5, "max": 1.0, "step": 0.01}),
                "num_sharp_points": ("INT", {"default": 204800, "min": 10000, "max": 500000, "step": 10000}),
                "num_uniform_points": ("INT", {"default": 204800, "min": 10000, "max": 500000, "step": 10000}),
                "num_latents": ("INT", {"default": 0, "min": 0, "max": 131072, "step": 1024}),
            }
        }
    
    RETURN_TYPES = ("ULTRASHAPE_MESH",)
    RETURN_NAMES = ("coarse_mesh",)
    FUNCTION = "process"
    CATEGORY = "UltraShape/Loaders"
    
    def process(self, model, mesh, device="auto", normalize_scale=0.99, num_sharp_points=204800, 
                num_uniform_points=204800, num_latents=0):
        """
        Convert HUNYUAN mesh to UltraShape coarse mesh format
        """
        # Import UltraShape dependencies
        try:
            from ultrashape.surface_loaders import SharpEdgeSurfaceLoader
            from ultrashape.utils import voxelize_from_point
            import sys
            import os
            
            # Ensure UltraShape is in path
            current_dir = os.path.dirname(os.path.abspath(__file__))
            ultrashape_dir = os.path.join(current_dir, "UltraShape-1.0")
            if ultrashape_dir not in sys.path:
                sys.path.insert(0, ultrashape_dir)
                
        except ImportError as e:
            raise ImportError(f"Failed to import UltraShape modules: {e}")
        
        # Import wrapper class
        try:
            from nodes import UltraShapeMeshWrapper
        except:
            # Define wrapper locally if import fails
            class UltraShapeMeshWrapper:
                def __init__(self, surface, voxel_idx, mesh_path, normalize_scale):
                    self.surface = surface
                    self.voxel_idx = voxel_idx
                    self.mesh_path = mesh_path
                    self.normalize_scale = normalize_scale
        
        print(f"[Bridge v{__version__}] Converting HUNYUAN mesh to UltraShape format...")
        
        # Convert mesh data to trimesh if needed
        if isinstance(mesh, dict):
            # Handle ComfyUI MESH format (vertices and faces as torch tensors)
            vertices = mesh.get('vertices', mesh.get('v'))
            faces = mesh.get('faces', mesh.get('f'))
            
            # Convert to numpy
            if isinstance(vertices, torch.Tensor):
                vertices = vertices.cpu().numpy()
            if isinstance(faces, torch.Tensor):
                faces = faces.cpu().numpy()
            
            # Create trimesh object
            trimesh_obj = trimesh.Trimesh(vertices=vertices, faces=faces)
        
        elif isinstance(mesh, trimesh.Trimesh):
            # Already a trimesh object
            trimesh_obj = mesh
        
        elif hasattr(mesh, 'vertices') and hasattr(mesh, 'faces'):
            # Handle ComfyUI's MESH wrapper class (comfy_api.latest._util.geometry_types.MESH)
            vertices = mesh.vertices
            faces = mesh.faces
            
            # Convert to numpy if needed
            if isinstance(vertices, torch.Tensor):
                vertices = vertices.cpu().numpy()
            elif hasattr(vertices, 'numpy'):
                vertices = vertices.numpy()
            
            if isinstance(faces, torch.Tensor):
                faces = faces.cpu().numpy()
            elif hasattr(faces, 'numpy'):
                faces = faces.numpy()
            
            # Handle batched format - ComfyUI may store as [batch, num_verts/faces, dims]
            if len(vertices.shape) == 3:
                # Batched: [B, N, 3] -> take first batch
                print(f"[Bridge v{__version__}] Detected batched vertices: shape {vertices.shape}, extracting first batch")
                vertices = vertices[0]
            
            if len(faces.shape) == 3:
                # Batched: [B, N, 3] -> take first batch
                print(f"[Bridge v{__version__}] Detected batched faces: shape {faces.shape}, extracting first batch")
                faces = faces[0]
            
            # Debug info
            print(f"[Bridge v{__version__}] Mesh data shapes - vertices: {vertices.shape}, faces: {faces.shape}")
            print(f"[Bridge v{__version__}] Vertices range: min={vertices.min():.3f}, max={vertices.max():.3f}")
            print(f"[Bridge v{__version__}] Faces range: min={faces.min()}, max={faces.max()}")
            
            # Validate face indices
            num_vertices = len(vertices)
            max_face_idx = faces.max()
            if max_face_idx >= num_vertices:
                raise ValueError(
                    f"Face indices out of range: max face index is {max_face_idx} but only have {num_vertices} vertices. "
                    f"This indicates malformed mesh data."
                )
            
            # Create trimesh object
            trimesh_obj = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            print(f"[Bridge v{__version__}] Converted ComfyUI MESH wrapper: {len(vertices)} vertices, {len(faces)} faces")
        
        else:
            raise TypeError(f"Unsupported mesh type: {type(mesh)}. Expected dict, trimesh.Trimesh, or object with vertices/faces attributes.")
        
        # Initialize surface loader
        loader = SharpEdgeSurfaceLoader(
            num_sharp_points=num_sharp_points,
            num_uniform_points=num_uniform_points,
        )
        
        # Process the trimesh object directly
        # The loader can accept a trimesh object instead of a file path
        try:
            surface = loader.process_trimesh(trimesh_obj, normalize_scale=normalize_scale)
        except AttributeError:
            # If process_trimesh doesn't exist, save to temp file and load
            import tempfile
            import time
            
            # Use delete=False and manually handle cleanup
            tmp_file = tempfile.NamedTemporaryFile(suffix='.glb', delete=False)
            tmp_path = tmp_file.name
            tmp_file.close()  # Close the file handle before trimesh writes to it
            
            try:
                print(f"[Bridge v{__version__}] Saving temp file: {tmp_path}")
                trimesh_obj.export(tmp_path)
                surface = loader(tmp_path, normalize_scale=normalize_scale)
            finally:
                # Retry cleanup with delay if file is locked
                for attempt in range(3):
                    try:
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
                        break
                    except PermissionError:
                        if attempt < 2:
                            time.sleep(0.1)  # Wait 100ms before retry
                        else:
                            print(f"[Bridge v{__version__}] Warning: Could not delete temp file {tmp_path} (still in use)")
        
        # Determine processing device (for voxelization - can be CPU to save VRAM)
        if device == "auto":
            # Auto mode: use model's device if available, otherwise CUDA if available
            if hasattr(model, 'device'):
                processing_device = model.device
            elif hasattr(model, 'pipeline') and hasattr(model.pipeline, 'device'):
                processing_device = model.pipeline.device
            else:
                processing_device = 'cuda' if torch.cuda.is_available() else 'cpu'
        elif device == "cuda":
            if not torch.cuda.is_available():
                print(f"[Bridge v{__version__}] Warning: CUDA requested but not available, falling back to CPU")
                processing_device = 'cpu'
            else:
                processing_device = 'cuda'
        else:  # device == "cpu"
            processing_device = 'cpu'
        
        # Determine final output device (must match model device for UltraShapeRefine)
        if hasattr(model, 'device'):
            output_device = model.device
        elif hasattr(model, 'pipeline') and hasattr(model.pipeline, 'device'):
            output_device = model.pipeline.device
        else:
            output_device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"[Bridge v{__version__}] Processing device: {processing_device} (mode: {device}), output device: {output_device}")
        
        # Move surface to processing device for voxelization
        surface = surface.to(processing_device, dtype=model.dtype)
        
        # Extract point cloud
        pc = surface[:, :, :3]  # [B, N, 3]
        
        # Use custom num_latents if specified
        token_num = num_latents if num_latents > 0 else model.token_num
        
        # Voxelize (on processing device - can be CPU to save VRAM)
        _, voxel_idx = voxelize_from_point(pc, token_num, resolution=model.voxel_res)
        
        # Ensure voxel_idx is on the processing device
        if isinstance(voxel_idx, torch.Tensor):
            voxel_idx = voxel_idx.to(processing_device)
        
        # Move final tensors to output device (must match model device for UltraShapeRefine)
        if processing_device != output_device:
            print(f"[Bridge v{__version__}] Moving tensors from {processing_device} to {output_device} for UltraShapeRefine compatibility")
            surface = surface.to(output_device)
            if isinstance(voxel_idx, torch.Tensor):
                voxel_idx = voxel_idx.to(output_device)
        
        # Create wrapper
        wrapper = UltraShapeMeshWrapper(
            surface=surface,
            voxel_idx=voxel_idx,
            mesh_path="<memory>",  # No file path since it's in memory
            normalize_scale=normalize_scale
        )
        
        print(f"[Bridge v{__version__}] Processed mesh: {surface.shape[1]} points, {voxel_idx.shape[1]} voxels")
        
        return (wrapper,)


# ==============================================================================
# Alternative: Simple Path Passthrough Node
# ==============================================================================

class HunyuanPathPassthrough:
    """
    Simple passthrough that takes HUNYUAN's saved file path and 
    reformats it for UltraShape if needed.
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_path": ("STRING", {"forceInput": True}),
            }
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("mesh_path",)
    FUNCTION = "process"
    CATEGORY = "UltraShape/Utilities"
    
    def process(self, file_path):
        """
        Format the path for UltraShape's Load Coarse Mesh node.
        Converts absolute paths to relative 'output/...' format if needed.
        """
        import os
        
        # Clean up the path
        path = file_path.strip().replace("\\", "/")
        
        # If it's already in the right format, return as-is
        if path.startswith("output/") or path.startswith("input/"):
            return (path,)
        
        # If it's a full path in the output directory, make it relative
        # This assumes ComfyUI's standard directory structure
        if "output" in path:
            parts = path.split("output/", 1)
            if len(parts) == 2:
                return (f"output/{parts[1]}",)
        
        # Otherwise return as-is
        return (path,)


# ==============================================================================
# Node Registration
# ==============================================================================

NODE_CLASS_MAPPINGS = {
    "HunyuanToUltraShapeBridge": HunyuanToUltraShapeBridge,
    "HunyuanPathPassthrough": HunyuanPathPassthrough,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HunyuanToUltraShapeBridge": f"HUNYUAN → UltraShape (Memory) v{__version__}",
    "HunyuanPathPassthrough": f"HUNYUAN → UltraShape (Path) v{__version__}",
}

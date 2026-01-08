# HUNYUAN to UltraShape Bridge

A ComfyUI custom node that bridges HUNYUAN 3D mesh generation with UltraShape mesh refinement, enabling seamless in-memory data transfer without intermediate file I/O.

## 🎯 Overview

This bridge eliminates the need to save GLB files between HUNYUAN's mesh generation and UltraShape's refinement process. Mesh data is passed directly in memory, improving workflow efficiency and reducing disk I/O overhead.

## ✨ Features

- ✅ **Direct Memory Transfer** - No intermediate GLB file I/O required
- ✅ **Device Management** - Smart device selection (auto/cuda/cpu) for VRAM optimization
- ✅ **Batched Format Support** - Handles ComfyUI MESH wrapper batched format `[1, N, 3]`
- ✅ **Windows Compatibility** - Proper file locking handling with retry logic
- ✅ **Comprehensive Error Handling** - Validates mesh data and provides helpful error messages
- ✅ **VRAM Optimization** - CPU-based voxelization option to save GPU memory

## 📋 Requirements

- ComfyUI 0.8.2+
- Python 3.10+
- PyTorch 2.0+
- [ComfyUI-UltraShape1](https://github.com/[ultrashape-repo]) custom node
- HUNYUAN 3D nodes (for mesh generation)

### Python Dependencies

```
torch >= 2.0.0
numpy >= 1.20.0
trimesh >= 3.9.0
```

## 🚀 Installation

### Option 1: Copy Single File (Recommended)

1. Copy `hunyuan_ultrashape_bridge.py` to your ComfyUI custom nodes directory:
   ```
   C:\ComfyUIData\custom_nodes\hunyuan_ultrashape_bridge.py
   ```

2. Restart ComfyUI

### Option 2: Clone Repository

1. Clone this repository into your ComfyUI custom nodes directory:
   ```bash
   cd C:\ComfyUIData\custom_nodes
   git clone https://github.com/rethink-studios/hunyuan-ultrashape-bridge.git
   ```

2. Restart ComfyUI

3. The node will appear in the Add Node menu under **UltraShape/Loaders** as:
   - `HUNYUAN → UltraShape (Memory) v1.1.0`
   - `HUNYUAN → UltraShape (Path) v1.1.0` (utility node)

## 📖 Usage

### Basic Workflow

```
ImageOnlyCheckpointLoader (HUNYUAN)
  ↓
KSampler
  ↓
VAEDecodeHunyuan3D
  ↓
VoxelToMesh
  ↓
HunyuanToUltraShapeBridge ← [Bridge node here]
  ↓
UltraShapeRefine
  ↓
UltraShapeSaveGLB
```

### Node Parameters

#### HunyuanToUltraShapeBridge

**Required Inputs:**
- `model`: ULTRASHAPE_MODEL - The UltraShape model loaded via UltraShapeLoadModel
- `mesh`: MESH - Mesh output from HUNYUAN's VoxelToMesh node

**Optional Parameters:**
- `device`: `["auto", "cuda", "cpu"]` (default: "auto")
  - **auto**: Automatically matches model device or uses CUDA if available
  - **cuda**: Forces GPU processing (with fallback warning if unavailable)
  - **cpu**: Uses CPU for voxelization (saves VRAM), then moves to GPU for UltraShape compatibility
  
- `normalize_scale`: `float` (default: 0.99, range: 0.5-1.0)
  - Scales mesh to fit unit cube
  - Lower values (0.5-0.7): More aggressive scaling
  - Higher values (0.95-1.0): Preserve original scale

- `num_sharp_points`: `int` (default: 204800, range: 10000-500000)
  - Number of points sampled along sharp edges and high-curvature areas
  - Higher = more detail on edges/features, but more memory

- `num_uniform_points`: `int` (default: 204800, range: 10000-500000)
  - Number of points sampled uniformly across the surface
  - Higher = smoother surfaces, but more memory

- `num_latents`: `int` (default: 0, range: 0-131072)
  - 0 = auto (uses model.token_num = 32768)
  - Custom values: Must match model expectations

### Device Selection Guide

**For 16GB VRAM Systems:**
```
device = "cpu"
```
This offloads voxelization to CPU, freeing VRAM for UltraShape refinement.

**For 24GB+ VRAM Systems:**
```
device = "auto"  or  device = "cuda"
```
Maximum speed with all operations on GPU.

## 🔧 Technical Details

### Mesh Data Format Handling

The bridge handles three mesh formats:
1. **Dict**: `{'vertices': tensor, 'faces': tensor}`
2. **trimesh.Trimesh**: Native trimesh object
3. **ComfyUI MESH wrapper**: Custom class with `.vertices` and `.faces` attributes

### Batched Format Detection

Automatically detects and extracts batched format `[1, N, 3]` → `[N, 3]`:
```python
if len(vertices.shape) == 3:  # [batch, num_verts, 3]
    vertices = vertices[0]     # Extract first batch
```

### Device Management

When `device="cpu"` is selected:
- Voxelization happens on CPU (saves VRAM)
- Final tensors are automatically moved to model's device (CUDA) for UltraShapeRefine compatibility
- This prevents device mismatch errors while optimizing memory usage

## 🐛 Troubleshooting

### Common Issues

**"Expected all tensors to be on the same device"**
- ✅ Fixed in v1.1.0 - Bridge now automatically moves tensors to correct device
- If still occurring, ensure you're using the latest version

**"Face indices out of range"**
- The bridge validates face indices against vertex count
- This indicates malformed mesh data from upstream nodes

**"PermissionError: The process cannot access the file"**
- ✅ Fixed in v1.0.2 - Added retry logic for Windows file cleanup
- Temporary files are automatically cleaned up with graceful fallback

**Out of Memory (OOM) Errors**
- Try setting `device = "cpu"` to offload voxelization
- Reduce `num_sharp_points` and `num_uniform_points` (e.g., 100000 each)

## 📝 Changelog

### v1.1.0 (2026-01-08)
- Added device selector feature (auto/cuda/cpu)
- Fixed device mismatch issues - tensors automatically moved to model device
- Improved VRAM management for low-VRAM systems

### v1.0.5 (2026-01-08)
- Fixed tensor device mismatch errors
- Ensured voxel_idx tensor is moved to model.device

### v1.0.4 (2026-01-08)
- Fixed voxelize_from_point return value unpacking

### v1.0.3 (2026-01-08)
- Fixed API compatibility with UltraShape voxelize_from_point

### v1.0.2 (2026-01-08)
- Fixed Windows file locking issues with retry logic

### v1.0.1 (2026-01-08)
- Fixed batched mesh format handling
- Added mesh validation and debug logging

### v1.0.0 (2026-01-08)
- Initial release
- Support for multiple mesh formats
- Memory-efficient bridge without file I/O

## 🙏 Acknowledgments & Credits

This project is a bridge/extension that enhances the integration between two amazing projects:

### Original Projects

**HUNYUAN 3D**
- Original authors and developers of the HUNYUAN 3D model and ComfyUI nodes
- For more information: [HUNYUAN 3D Repository](https://github.com/[hunyuan-repo])
- We thank the HUNYUAN team for their excellent 3D generation work

**UltraShape**
- Original authors and developers of UltraShape mesh refinement
- ComfyUI integration: [ComfyUI-UltraShape1](https://github.com/[ultrashape-repo])
- We thank the UltraShape team for their innovative mesh refinement technology

**ComfyUI**
- The amazing workflow framework that makes this all possible
- [ComfyUI Repository](https://github.com/comfyanonymous/ComfyUI)
- We thank the ComfyUI team for their excellent platform

### This Bridge

This bridge node was created by **RETHINK Studios** to:
- Eliminate intermediate file I/O between HUNYUAN and UltraShape
- Improve workflow efficiency in ComfyUI
- Provide better VRAM management options
- Enhance the user experience when combining these two powerful tools

**We do not claim ownership of HUNYUAN 3D or UltraShape.** This is purely a compatibility bridge that enhances the integration between these existing projects.

## 📄 License

This bridge node is provided under the MIT License. Please note:

- This bridge code is MIT licensed
- HUNYUAN 3D and UltraShape have their own licenses - please respect their original licenses
- ComfyUI has its own license - please respect ComfyUI's license

See [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly with both HUNYUAN and UltraShape
5. Submit a pull request with clear description

## 📧 Support

For issues, questions, or feature requests:
- Open an issue on GitHub
- Check the troubleshooting section above
- Review ComfyUI console logs for detailed error messages

## ⚠️ Disclaimer

This is an unofficial bridge node. It is not affiliated with, endorsed by, or associated with:
- The HUNYUAN 3D project
- The UltraShape project
- ComfyUI (beyond being a custom node)

This bridge is provided "as-is" for the convenience of the community.

---

**Made with ❤️ by RETHINK Studios for the ComfyUI community**

*Version 1.1.0 - January 8, 2026*

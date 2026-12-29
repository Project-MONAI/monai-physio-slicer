# Modified from Slicer's Default extension template; see LICENSES/Slicer.txt.
cmake_minimum_required(VERSION 3.28.0...3.28.0 FATAL_ERROR)

project(MONAIPhysio)

set(EXTENSION_HOMEPAGE "https://github.com/Project-MONAI/monai-physio-slicer")
set(EXTENSION_CATEGORY "Simulation")
set(EXTENSION_CONTRIBUTORS "Stephen Aylward")
set(EXTENSION_DESCRIPTION "Simulate physiological motion and connect 3D Slicer to NVIDIA Omniverse using MONAI-Physio: view OpenUSD files and the 3D or 4D scene in MONAI-Physio's viewer, export surface or volumetric models as OpenUSD assets, and predict respiratory lung motion, cardiac heart motion, or both together from one chest CT (surfaces, 4D-CT and animated USD), and the aortic blood flow (1D, 3D rigid-wall or 3D fluid-structure interaction) driven by the simulated heartbeat. Setup downloads PyTorch and MONAI-Physio; the simulations need a CUDA GPU.")
set(EXTENSION_ICONURL "https://raw.githubusercontent.com/Project-MONAI/monai-physio-slicer/main/MONAIPhysioUSDViewer/Resources/Icons/MONAIPhysioUSDViewer.png")
set(EXTENSION_SCREENSHOTURLS "https://raw.githubusercontent.com/Project-MONAI/monai-physio-slicer/main/docs/images/usd-viewer.png https://raw.githubusercontent.com/Project-MONAI/monai-physio-slicer/main/docs/images/simulation.png https://raw.githubusercontent.com/Project-MONAI/monai-physio-slicer/main/docs/images/workflow.png")
set(EXTENSION_DEPENDS "NA")
set(EXTENSION_STATUS "Experimental")

find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

add_subdirectory(MONAIPhysioUSDViewer)
add_subdirectory(MONAIPhysioSimulation)
add_subdirectory(MONAIPhysioAortaFlow)

include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})

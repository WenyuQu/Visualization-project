# Method and third-party source

Jerman (Wenyu) is the trajectory-to-geometry workflow used for the Jerman panel in the Rat and Tracks comparison. The vote raster, square-root multiscale response, physical cross-section estimator and sparse VesselVio graph follow that workflow. The portable data readers, command-line entry point and file export are supplied for running it on another dataset.

* T. Jerman and colleagues, Enhancement of vascular structures in 3D and 2D angiographic images, IEEE Transactions on Medical Imaging (2016). The numerical response in core/enhance.py is the project's independent Python implementation. https://doi.org/10.1109/TMI.2016.2550102
* VesselVio by Jacob R. Bumgarner and collaborators. The original computation modules in third_party/VesselVio generate the isotropic radius lookup table at runtime. They come from revision db256edb97876ff9993cb58869cfe875ed1e1d59. The Python 3.14 port updates the Matplotlib colormap lookup and the scikit-image Lee skeletonization calls in the vendored helpers. Their copyright notices and GNU GPL v3 license are included. https://github.com/JacobBumgarner/VesselVio/tree/db256edb97876ff9993cb58869cfe875ed1e1d59
* Chavignon and colleagues' public rat-brain trajectories illustrate the MATLAB tracks layout. https://doi.org/10.5281/zenodo.10204813

The example generator produces artificial trajectories. The runtime reads the input path you choose.

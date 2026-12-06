"""Geostatistical modeling and resource estimation routines.

Submodules
----------
- `core`: Polygonal estimation, kriging systems, anisotropy, reporting, and spatial utilities.
- `declustering`: Spatial cell declustering and sensitivity analysis.
- `compositing`: Down-hole interval compositing and high-grade capping.
- `eda`: Exploratory data analysis, contact profiles, and normal score transforms.
- `reserves`: Resource-to-reserve conversion, modifying factors, and reconciliation.
- `qaqc`: Quality assurance and quality control (CRMs, blanks, duplicates).
- `classification`: Drill spacing, slope of regression, and kriging variance categorization.
- `variograms`: Experimental semivariograms, downhole variograms, variogram mapping, and model fitting.
- `grid`: 2D/3D regular grid interpolation (IDW, Nearest Neighbor, Simple Kriging, Ordinary Kriging, SGS).
- `block`: 3D block model estimation and stochastic simulation (IDW, Nearest Neighbor, SK, OK, SGS).
- `transfer_functions`: Non-linear transfer functions and volumetric uncertainty for conditional simulations.
- `plot`: Geostatistical visualizations, diagnostic charts, and spatial mapping.
"""

from .core import *
from .declustering import *
from .domains import *
from .eda import *
from .geometry import *
from .block import *
from .transfer_functions import *
from .variograms import *
from .plot import *
from .estimation import *
from .simulation import *

# TODO: i wonder if it could make more sense to have a data prep file or folder, then an estimation file or folder, then like an analysis or something file or folder

# TODO: Consider instead of a block and grid break up or organization (we could keep those), we have files for each method. Kriging (or a simple and ordinary file), sgs, lugs, idw, nearest neighbour, polygonal, etc. or maybe a solvers.py or solvers/ folder

# TODO: consider making some file for a spatial.py or anistropy.py for the anistropy functions.

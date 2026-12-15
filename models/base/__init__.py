from .eeg_conformer import Conformer
from .eegnet import EEGNet
from .mbszeegnet import MBSzEEGNet
from .oh_cnn import Oh_CNN
from .sccnet import SCCNet
from .shallowconvnet import ShallowConvNet
from .szhnn import SzHNN

__all__ = [
    # ./eeg_conformer.py
    "Conformer",
    
    # ./eegnet.py
    "EEGNet",
    
    # ./mbszeegnet
    "MBSzEEGNet",
    
    # ./oh_cnn.py
    "Oh_CNN",
    
    # ./sccnet.py
    "SCCNet",
    
    # ./shallowconvnet.py
    "ShallowConvNet",
    
    # ./szhnn.py
    "SzHNN"
]
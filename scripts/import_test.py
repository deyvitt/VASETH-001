import sys
sys.path.append(r'c:\Users\User\OneDrive\Documents\VASETH\VASETH-001')
from configurations.config import config
from model.model import VASETHModel
m = VASETHModel(config)
print('VASETHModel instanced OK')
print('modules:', list(m._modules.keys()))

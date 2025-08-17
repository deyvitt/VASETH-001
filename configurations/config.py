import yaml
import os

class Config:
    def __init__(self):
        with open(os.path.join(os.path.dirname(__file__), 'config.yml'), 'r') as f:
            self.config = yaml.safe_load(f)
    
    def __getattr__(self, name):
        if name in self.config:
            return self.config[name]
        raise AttributeError(f"No such configuration: {name}")

config = Config() 
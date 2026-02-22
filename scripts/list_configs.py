"""
Display all available training configurations
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import list_configs

if __name__ == "__main__":
    list_configs()

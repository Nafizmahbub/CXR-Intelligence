"""Run once locally: python scripts/seed_demo_users.py. Existing accounts are preserved."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.accounts import seed_demo_users

if __name__ == '__main__':
    destination = ROOT / 'DEMO_CREDENTIALS.txt'
    count = seed_demo_users(destination)
    print(f'Created {count} dummy accounts. Credentials: {destination}')

"""Check the locally supplied external source tree without fetching code."""
from common import check_sources

if __name__ == '__main__':
    check_sources()
    print('Verified the reader runtime manifest and 17 fixed-source destinations.')

"""Choose the vector-task trainer when a factory is supplied, else use legacy smoke configs."""
import sys
if __name__ == '__main__':
    if any(x.split('=')[0]=='--factory' for x in sys.argv):
        from bridge import main
    else:
        from smoke_test import main
    main()

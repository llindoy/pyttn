
try:
    __cuda_import = True
    class CudaEnvironment:
        def __init__(self):
            """"""
            pass
except ImportError:
    __cuda_import = False


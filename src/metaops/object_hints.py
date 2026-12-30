"""Preserve serialized object copies and clear resized padding in FIFO order."""

import os


def install_object_hints():
    """Install once before distributed object collectives on the async transport."""
    if os.getenv("METAOPS_NCCL_TRANSPORT") != "async_tcp":
        return
    import ctypes as c
    from functools import wraps

    import torch
    import torch.distributed.distributed_c10d as c10d

    runtime = c.CDLL(None)
    control = getattr(runtime, "metaops_cuda_h2d_control", None)
    serialize = c10d._object_to_tensor

    @wraps(serialize)
    def sized(*args, **kwargs):
        # _object_to_tensor performs the H2D before returning its byte tensor.
        previous = control(1) if control else None
        try:
            tensor, size = serialize(*args, **kwargs)
        finally:
            if control:
                control(previous)
        if tensor.dtype == torch.uint8 and tensor.is_contiguous():
            tensor._metaops_serialized_bytes = tensor.numel()
        return tensor, size

    def wrap_gather(gather, input_name):
        @wraps(gather)
        def padded(*args, **kwargs):
            tensor = args[1] if len(args) > 1 else kwargs.get(input_name)
            length = getattr(tensor, "_metaops_serialized_bytes", None)
            if length is not None:
                del tensor._metaops_serialized_bytes
                extra = tensor.numel() - length
                if extra > 0 and tensor.dtype == torch.uint8 and tensor.is_contiguous():
                    if tensor.is_cuda:
                        clear = runtime.cudaMemsetAsync
                        clear.argtypes = [c.c_void_p, c.c_int, c.c_size_t, c.c_void_p]
                        stream = torch.cuda.current_stream(tensor.device).cuda_stream
                        if clear(tensor.data_ptr() + length, 0, extra, stream):
                            raise RuntimeError("cannot enqueue object padding")
                    else:
                        tensor.narrow(0, length, extra).zero_()
            return gather(*args, **kwargs)

        padded._metaops_padding = True
        return padded

    if not getattr(serialize, "_metaops_padding", False):
        sized._metaops_padding = True
        c10d._object_to_tensor = sized
    for name in ("all_gather", "all_gather_single", "all_gather_into_tensor"):
        gather = getattr(c10d, name, None)
        if gather and not getattr(gather, "_metaops_padding", False):
            input_name = "tensor" if name == "all_gather" else "input_tensor"
            setattr(c10d, name, wrap_gather(gather, input_name))

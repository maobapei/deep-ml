import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

# Tạo hàm cho dữ liệu x đi lần lượt qua từng bước (block)
def run_blocks(blocks, x, use_checkpoint=False):
    # TODO: apply each block in sequence to x
    # TODO: when use_checkpoint is True, run each block through
    #       checkpoint(...) with use_reentrant explicitly set to False

    for block in  blocks:
    # Nếu bật chế độ tiết kiệm bàn (use_checkpoint=True):
    # Nhờ PyTorch bọc bước này lại — làm xong vứt nháp trung gian,
    # lúc nào backward cần thì tự tính lại từ đầu vào x của bước đó.
        if use_checkpoint:
            x = checkpoint(block, x, use_reentrant = False)
        # Nếu không bật (False): làm bình thường, giữ lại hết nháp trên bàn cho nhanh
        else:
            x = block(x)
    # Trả về kết quả sau khi đi hết tất cả các bước
    return x

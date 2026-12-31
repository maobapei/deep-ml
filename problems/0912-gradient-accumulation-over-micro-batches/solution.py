import torch

def accumulated_step(model, micro_batches, optimizer, criterion):
    # TODO: zero grads, accumulate over micro-batches with proper scaling, step once, return mean loss
    # Đếm xem có tổng cộng bao nhiêu bao gạo nhỏ (micro_batches)
    n = len(micro_batches)

    # 1. Xóa sạch nháp gradient cũ ĐÚNG 1 LẦN ở đầu để bắt đầu cộng dồn từ 0
    optimizer.zero_grad()
    # Chuẩn bị biến đếm để cộng dồn loss "thật" (chỉ để báo cáo cuối cùng)
    total_loss = 0
    # 2. Lần lượt bê từng bao gạo (x, y) nhỏ vào xử lý
    for x, y in micro_batches:
        # Cho model đoán thử trên bao gạo nhỏ này
        out = model(x)
        # Tính xem bao gạo nhỏ này đoán sai bao nhiêu
        loss = criterion(out, y)
        # Ghi lại con số sai số THẬT (dùng .item() để lấy số Python bình thường, không dính đồ thị đạo hàm)
        total_loss += loss.item()
        # Chia sai số cho N rồi mới gọi .backward() để PyTorch tự cộng dồn đạo hàm
        (loss / n).backward()
    

  # 3. Bê xong đủ N bao rồi mới chốt sổ cập nhật trọng số ĐÚNG 1 LẦN
    optimizer.step()
  # 4. Trả về trung bình sai số THẬT của cả N bao gạo (dưới dạng float)
    return float(total_loss / n)

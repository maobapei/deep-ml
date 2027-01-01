import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # Để biết mức trung bình của từng token là bao nhiêu mà kéo nó về giữa (tâm 0)
    mu = x.mean(dim=-1, keepdim=True)

    # Để đo xem các số trong token đó đang xòe rộng hay co cụm, chuẩn bị kéo về cùng 1 mức chuẩn
    var = x.var(dim=-1, unbiased=False, keepdim=True)

    # Để đưa mọi token về cùng mặt bằng (trung bình ~0, độ xòe ~1) giúp mạng học ổn định, không bị số nổ quá to hay teo quá nhỏ
    x_norm = (x - mu) / torch.sqrt(var + eps)

    # Để AI vẫn tự do phóng to/thu nhỏ (gamma) hoặc dịch chuyển lên/xuống (beta) những đặc trưng nó thấy quan trọng
    return gamma * x_norm + beta
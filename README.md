# ml-inference-api

Dịch vụ API suy luận (inference) cho mô hình phân loại **UCI Dry Bean** (`MLP [256, 256, 128]`), dùng để bắc cầu từ nền tảng Backend (`FastAPI`, `PostgreSQL`, `pytest`, `Docker`, `CI`) sang kỹ thuật hệ thống AI.

## Block 0 — Xuất model & scaler

Script `scripts/export_model.py` tái lập mô hình tốt nhất (`L2 1e-3`) từ `dry_bean_splits.npz` (không chỉnh sửa repo môn học cũ) và lưu:
- `artifacts/model.pt` (`state_dict()` của PyTorch)
- `artifacts/scaler.joblib` (`StandardScaler` đã `fit` trên tập train)
- `artifacts/metadata.json` (16 tên đặc trưng, 7 nhãn đầu ra, kiến trúc và metric tập test thực tế)

### Chạy Block 0 bằng `.venv` sẵn có

```powershell
D:\machine_learning\final\dl-optimization-and-ecg-arrhythmia\.venv\Scripts\python.exe scripts\export_model.py
```

*(Hoặc tạo `.venv` riêng và cài gói trong `requirements.txt` nếu muốn chạy tách biệt).*

# Lab 4 — SVM trên ảnh X-quang ngực

Bài 3 cài soft-margin SVM tuyến tính bằng NumPy và huấn luyện bằng SGD. Bài 4 so sánh mô hình này với `SGDClassifier(loss="hinge")` của scikit-learn. Cả hai dùng ảnh xám resize về 512 × 512 pixel và đánh giá với `PNEUMONIA` là lớp dương.

## Chuẩn bị

Cần Python 3.10 trở lên. Cài các thư viện từ thư mục chứa mã.

```console
python -m pip install -r requirements.txt
```

Tải bộ ảnh và đặt dữ liệu theo cấu trúc dưới đây. Nếu tệp ZIP có hai tầng `chest_xray`, hãy chọn thư mục trực tiếp chứa `train` và `test`. [Chest X-Ray Images (Pneumonia) trên Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

```text
archive/
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```

## Chạy bài

Chạy bài 3 để huấn luyện và đánh giá mô hình NumPy.

```console
python main.py
```

Chạy bài 4 để huấn luyện cả hai mô hình và in kết quả trên cùng tập test.

```console
python assignment_4.py
```

## Kết quả

Cả hai mô hình được huấn luyện trong 8 epoch trên 5.216 ảnh và đánh giá trên 624 ảnh test.

| Mô hình | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| NumPy + SGD (bài 3) | 0.6771 | 1.0000 | 0.8075 |
| scikit-learn (bài 4) | 0.6973 | 0.9923 | 0.8190 |

Scikit-learn cho Precision và F1 cao hơn. Mô hình NumPy phát hiện đủ 390 ảnh viêm phổi trong tập test, còn mô hình scikit-learn bỏ sót 3 ảnh.

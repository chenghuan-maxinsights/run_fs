# Fast-FoundationStereo mcap Pipeline

從 `.mcap` 檔案讀取左右魚眼相機影像，做 stereo rectify 後送進 Fast-FoundationStereo 推理深度，結果寫回新的 `.mcap` channel。

---

## 需求

- NVIDIA GPU
- [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- Docker

---

## 安裝步驟

### 1. 載入 Docker image

```bash
docker load < ffs-pipeline.tar.gz
```

### 2. 下載 weights

從 [Fast-FoundationStereo 官方](https://github.com/NVlabs/Fast-FoundationStereo) 下載 weights，放到你自己的資料夾，例如：

```
/home/user/weights/23-36-37/model_best_bp2_serialize.pth
```

### 3. 準備 stereo_calibration.json from Bolun's code

需要一個包含左右相機 extrinsic 的 json 檔，格式如下：

```json
{
  "rotation_matrix": [[...], [...], [...]],
  "translation_vector": [x, y, z]
}
```

---

## 執行

```bash
docker run --rm --gpus all \
  -v /path/to/weights:/app/Fast-FoundationStereo/weights \
  -v /path/to/data:/data \
  ffs-pipeline:latest \
    --mcap_in  /data/input.mcap \
    --mcap_out /data/output_with_depth.mcap \
    --left_topic  /left-camera/image-raw \
    --right_topic /right-camera/image-raw \
    --left_info_topic  /left-camera/camera-info \
    --right_info_topic /right-camera/camera-info \
    --depth_topic /left-camera/depth \
    --stereo_json /data/stereo_calibration.json \
    --ffs_ckpt /app/Fast-FoundationStereo/weights/23-36-37/model_best_bp2_serialize.pth
```

### 參數說明

| 參數 | 說明 | 預設值 |
|---|---|---|
| `--mcap_in` | 輸入 mcap 檔案路徑 | 必填 |
| `--mcap_out` | 輸出 mcap 檔案路徑 | 必填 |
| `--left_topic` | 左相機 image topic | `/left-camera/image-raw` |
| `--right_topic` | 右相機 image topic | `/right-camera/image-raw` |
| `--left_info_topic` | 左相機 camera-info topic | `/left-camera/camera-info` |
| `--right_info_topic` | 右相機 camera-info topic | `/right-camera/camera-info` |
| `--depth_topic` | 輸出深度 topic 名稱 | `/left-camera/depth` |
| `--stereo_json` | stereo_calibration.json 路徑 | 必填 |
| `--ffs_ckpt` | FFS weights .pth 路徑 | 見上方預設 |
| `--scale` | 推理時影像縮放比例 | `0.6` |
| `--valid_iters` | FFS refinement 次數（越多越準但越慢） | `8` |

---

## 輸出

`output_with_depth.mcap` 包含所有原始 channel，加上新的深度 channel（`foxglove.CompressedImage` 格式，可在 Foxglove Studio 直接播放）。

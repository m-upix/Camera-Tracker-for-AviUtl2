# Camera Tracker for AviUtl2

動画からカメラモーションを解析し、最終的に **AviUtl2 で利用できるカメラデータを生成すること** を目的とした Python 製のツールです。

現在は Visual Odometry / Structure from Motion (SfM) の基礎パイプラインを段階的に実装しています。

---

## ✨ 現在実装済み

### 第1段階

* 動画読み込み
* 動画情報取得
* フレーム抽出

### 第2段階

* ORB 特徴点検出
* 特徴点画像保存
* 特徴点数 CSV 出力

### 第3段階

* BFMatcher による特徴点マッチング
* Lowe's Ratio Test
* マッチ画像保存
* マッチ数 CSV 出力

### 第4段階

* Essential Matrix 推定
* `recoverPose()` による相対姿勢推定
* Rotation / Translation 出力
* Inlier 数の記録

---

## 🗺️ 開発ロードマップ

### 第5段階（予定）

* カメラ軌跡の構築
* 姿勢の累積
* ワールド座標系への変換

### 第6段階（予定）

* 軌跡の最適化
* 外れ値除去
* 平滑化
* Bundle Adjustment

### 第7段階（予定）

* AviUtl2 カメラデータ生成
* CSV / JSON エクスポート

### 第8段階（予定）

* GUI
* リアルタイムプレビュー
* 解析設定画面

---

## 📦 フォルダ構成

```text
Camera-Tracker-for-AviUtl2/
│
├── main.py
├── config.py
├── requirements.txt
├── README.md
│
├── input/
│   └── sample.mp4
│
├── output/
│   ├── frames/
│   ├── features/
│   ├── tracks/
│   ├── poses/
│   └── logs/
│
└── modules/
    ├── video_loader.py
    ├── frame_extractor.py
    ├── feature_detector.py
    ├── feature_tracker.py
    ├── pose_estimator.py
    └── pipeline.py
```

---

## ⚙️ 必要環境

* Python 3.12 以上
* Windows 10 / 11
* OpenCV
* NumPy

---

## 🚀 インストール

```bash
git clone https://github.com/m-upix/Camera-Tracker-for-AviUtl2.git
cd Camera-Tracker-for-AviUtl2

pip install -r requirements.txt
```

---

## ▶️ 実行方法

1. `input/` フォルダに動画ファイルを配置
2. 以下を実行

```bash
python main.py
```

解析結果は `output/` に保存されます。

---

## 📊 出力例

### 特徴点数

```csv
frame,keypoints
000001,2456
000002,2513
```

### マッチ数

```csv
frame1,frame2,matches
000001,000002,1835
000002,000003,1798
```

### 姿勢推定

```json
{
  "frame1": "000001",
  "frame2": "000002",
  "rotation": [[...]],
  "translation": [[...]],
  "inliers": 1523
}
```

---

## 🏗️ パイプライン

```text
VideoLoader
    ↓
FrameExtractor
    ↓
FeatureDetector (ORB)
    ↓
FeatureTracker (BFMatcher)
    ↓
PoseEstimator (Essential Matrix + recoverPose)
```

---

## ⚠️ 注意事項

* 現在は **相対姿勢推定のみ** 実装しています。
* 実際の移動距離（スケール）は推定できません。
* 動きの少ない動画やブレの大きい動画では精度が低下する場合があります。

---

## 📄 ライセンス

MIT License

---

## 🙋 開発メモ

このプロジェクトは **GitHub Copilot を活用しながら段階的に開発** しています。
各段階で設計レビューを行い、責務分離・拡張性・保守性を重視しています。

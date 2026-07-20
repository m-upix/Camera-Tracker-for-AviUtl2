# Camera Motion Analyzer

Pythonで開発された、動画からカメラモーションを解析するデスクトップアプリケーション。

## プロジェクト概要

Camera Motion Analyzerは動画ファイルからカメラの動きを抽出・解析し、将来的にはAviUtl2で利用可能なカメラデータを生成するソフトウェアです。段階的に開発を進めています。

### Stage 1 ✅
- 動画ファイルの読み込み
- 動画メタデータの抽出
- フレーム画像のPNG形式での抽出

### Stage 2 ✅
- ORB特徴点検出
- 特徴点の可視化とキーポイントマーカー
- 特徴点統計情報のCSV出力

### Stage 3 ✅
- ORBディスクリプタによる特徴点マッチング
- マッチング結果の可視化
- マッチング統計情報のCSV出力

### 今後の予定
- 特徴点追跡（Optical Flow）
- カメラ姿勢推定（Visual Odometry / SfM）
- Bundle Adjustmentとモーション最適化
- AviUtl2カメラデータのエクスポート
- GUIインターフェース

## 必要環境

- Python 3.12以上
- OpenCV (opencv-python)
- NumPy

## インストール

1. リポジトリをクローン
```bash
git clone https://github.com/m-upix/Camera-Tracker-for-AviUtl2.git
cd Camera-Tracker-for-AviUtl2
```

2. 仮想環境を作成
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

3. 依存ライブラリをインストール
```bash
pip install -r requirements.txt
```

## 使用方法

1. `input/`ディレクトリに動画ファイルを配置
   - 対応形式: MP4, MOV, AVI, MKV

2. アプリケーションを実行
```bash
python main.py
```

3. 出力ファイル：
   - **抽出フレーム**: `output/frames/` (PNG形式)
   - **特徴点画像**: `output/features/` (キーポイント描画済み)
   - **マッチング画像**: `output/tracks/` (マッチング結果の可視化)
   - **統計情報**: 
     - `output/features/features.csv` (特徴点統計)
     - `output/tracks/matches.csv` (マッチング統計)

## プロジェクト構成

```
CameraMotionAnalyzer/
├── main.py                 # メインアプリケーション
├── config.py               # 設定ファイル
├── requirements.txt        # 依存ライブラリ
├── README.md               # このファイル
│
├── input/                  # 入力動画ディレクトリ
├── output/
│   ├── frames/             # 抽出フレーム画像 (Stage 1)
│   ├── features/           # 特徴点描画画像 (Stage 2)
│   ├── tracks/             # マッチング結果画像 (Stage 3)
│   └── logs/               # アプリケーションログ
│
└── modules/
    ├── __init__.py
    ├── video_loader.py     # 動画読み込みとメタデータ抽出
    ├── frame_extractor.py  # フレーム抽出と保存
    ├── feature_detector.py # ORB特徴点検出と可視化
    └── feature_tracker.py  # 特徴点マッチングと追跡
```

## 機能詳細

### Stage 1: 動画処理
- **動画情報表示**: ファイル名、解像度、FPS、フレーム数、長さ、コーデック
- **フレーム抽出**: ゼロパッド付きのPNGファイル（000001.png、000002.png等）へ抽出
- **進捗表示**: フレーム抽出時の進捗表示

### Stage 2: 特徴点検出
- **ORB特徴点検出**: OpenCV標準のORBアルゴリズムを使用
  - デフォルト: 画像ごと5000特徴点
  - config.pyから変更可能
- **特徴点の可視化**: キーポイントを描画した画像を生成
- **CSV出力**: フレーごとの統計情報
  - フレームファイル名
  - 検出された特徴点数
  - 画像ごとの平均特徴点数

### Stage 3: 特徴点マッチング
- **BFMatcherによるマッチング**: OpenCVの標準マッチャーを使用
  - NORM_HAMMING距離計測
  - knnMatch (k=2)による2近傍マッチング
- **Lowe's Ratio Test**: マッチ精度向上
  - デフォルト閾値: 0.75
  - config.pyから変更可能
- **マッチング結果の可視化**:
  - 連続フレーム間のマッチを描画
  - ファイル名形式: `000001_000002.png`
- **CSV出力**: マッチング統計情報
  - フレームペア番号
  - マッチ数
  - ペアごとの平均マッチ数

### エラーハンドリング
以下のケースに対応：
- 入出力ディレクトリが存在しない
- 動画ファイルが見つからない
- 非対応の動画形式
- 動画ファイルが開けない
- フレーム読み込み/書き込み失敗
- 特徴点が抽出できない
- PNG保存失敗
- CSV保存失敗

## 設定

`config.py`で以下をカスタマイズ可能：

```python
# Stage 1
FRAME_FILENAME_FORMAT = "{:06d}.png"

# Stage 2
ORB_FEATURE_COUNT = 5000

# Stage 3
RATIO_TEST = 0.75  # Lowe's Ratio Test閾値
```

## コード品質

以下の原則に従い実装：
- PEP 8スタイルガイドライン準拠
- 全関数に型ヒントを使用
- 詳細なDocstring
- モジュール化された保守性の高いアーキテクチャ
- 明確な責務の分離
- 適切な例外処理

## 設計原則

### モジュラー性と拡張性
- 各処理が独立したモジュール化
- `FeatureTracker`クラスはマッチャーアルゴリズムを内部に閉じ込め、将来BFMatcher→FLANN→LightGlueへの置き換えが容易
- Stage 4以降（カメラ姿勢推定など）への継続発展を想定した設計

### 既存コードへの最小限の影響
- Stage 3実装では既存コードを可能な限り変更しない
- 新しい機能を新しいモジュールとして追加
- 後方互換性を維持

## 開発メモ

このプロジェクトは長期開発を前提とした設計：
- **保守性**: 明確なコード構成とドキュメント
- **拡張性**: 新機能追加が容易な設計
- **可読性**: 統一されたネーミングとスタイル

## ライセンス

このプロジェクトはオープンソースで、GitHubで公開されています。

## 作成者

m-upix

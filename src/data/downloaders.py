"""公開數據集下載器

從 UCI, Kaggle 等來源下載公開數據集。
"""

import hashlib
import zipfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from loguru import logger

try:
    import httpx

    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False


@dataclass
class DownloadableDataset:
    """可下載的數據集資訊"""

    name: str
    url: str
    description: str
    file_type: str = "csv"  # csv, zip, json, excel
    size_mb: float = 0.0
    checksum: Optional[str] = None
    license: str = ""
    columns: List[str] = field(default_factory=list)
    preprocessing: Optional[str] = None  # 預處理函數名稱
    tags: List[str] = field(default_factory=list)


class BaseDownloader(ABC):
    """下載器基礎類別"""

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or Path("data/raw")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if not HTTPX_AVAILABLE:
            logger.warning("httpx not installed. Download functionality limited.")

    @abstractmethod
    def list_datasets(self) -> List[DownloadableDataset]:
        """列出可下載的數據集"""
        pass

    @abstractmethod
    def download(self, name: str) -> Path:
        """下載數據集"""
        pass

    def _download_file(
        self,
        url: str,
        filename: str,
        checksum: Optional[str] = None,
    ) -> Path:
        """下載檔案到快取目錄"""
        if not HTTPX_AVAILABLE:
            raise ImportError(
                "httpx is required for downloading. Install with: pip install httpx"
            )

        filepath = self.cache_dir / filename

        # 檢查是否已存在
        if filepath.exists():
            if checksum and self._verify_checksum(filepath, checksum):
                logger.info(f"Using cached file: {filepath}")
                return filepath

        logger.info(f"Downloading: {url}")

        with httpx.Client(follow_redirects=True, timeout=300) as client:
            response = client.get(url)
            response.raise_for_status()

            with open(filepath, "wb") as f:
                f.write(response.content)

        # 驗證 checksum
        if checksum and not self._verify_checksum(filepath, checksum):
            filepath.unlink()
            raise ValueError(f"Checksum verification failed for {filename}")

        logger.info(f"Downloaded: {filepath}")
        return filepath

    def _verify_checksum(self, filepath: Path, expected: str) -> bool:
        """驗證檔案 checksum"""
        sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest() == expected

    def _extract_zip(self, zip_path: Path, extract_to: Optional[Path] = None) -> Path:
        """解壓 ZIP 檔案"""
        extract_to = extract_to or self.cache_dir
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_to)
        return extract_to


class UCIDownloader(BaseDownloader):
    """UCI Machine Learning Repository 下載器"""

    BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/"

    # 預定義的 UCI 數據集
    DATASETS = {
        "iris": DownloadableDataset(
            name="iris",
            url="https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data",
            description="Iris flower dataset - 3 classes, 4 features",
            file_type="csv",
            size_mb=0.004,
            columns=[
                "sepal_length",
                "sepal_width",
                "petal_length",
                "petal_width",
                "class",
            ],
            tags=["classification", "categorical"],
        ),
        "wine": DownloadableDataset(
            name="wine",
            url="https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data",
            description="Wine recognition dataset - 3 classes, 13 features",
            file_type="csv",
            size_mb=0.01,
            columns=[
                "class",
                "alcohol",
                "malic_acid",
                "ash",
                "alcalinity_of_ash",
                "magnesium",
                "total_phenols",
                "flavanoids",
                "nonflavanoid_phenols",
                "proanthocyanins",
                "color_intensity",
                "hue",
                "od280_od315",
                "proline",
            ],
            tags=["classification", "multi_variate"],
        ),
        "auto_mpg": DownloadableDataset(
            name="auto_mpg",
            url="https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data",
            description="Auto MPG dataset - fuel consumption prediction",
            file_type="csv",
            size_mb=0.03,
            columns=[
                "mpg",
                "cylinders",
                "displacement",
                "horsepower",
                "weight",
                "acceleration",
                "model_year",
                "origin",
                "car_name",
            ],
            preprocessing="auto_mpg",
            tags=["regression", "correlation"],
        ),
        "adult": DownloadableDataset(
            name="adult",
            url="https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
            description="Adult Census Income dataset",
            file_type="csv",
            size_mb=3.8,
            columns=[
                "age",
                "workclass",
                "fnlwgt",
                "education",
                "education_num",
                "marital_status",
                "occupation",
                "relationship",
                "race",
                "sex",
                "capital_gain",
                "capital_loss",
                "hours_per_week",
                "native_country",
                "income",
            ],
            tags=["classification", "categorical", "large"],
        ),
        "abalone": DownloadableDataset(
            name="abalone",
            url="https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data",
            description="Abalone age prediction dataset",
            file_type="csv",
            size_mb=0.19,
            columns=[
                "sex",
                "length",
                "diameter",
                "height",
                "whole_weight",
                "shucked_weight",
                "viscera_weight",
                "shell_weight",
                "rings",
            ],
            tags=["regression", "correlation"],
        ),
    }

    def list_datasets(self) -> List[DownloadableDataset]:
        """列出可用的 UCI 數據集"""
        return list(self.DATASETS.values())

    def download(self, name: str) -> Path:
        """下載 UCI 數據集"""
        if name not in self.DATASETS:
            raise KeyError(f"Unknown UCI dataset: {name}")

        dataset = self.DATASETS[name]
        filename = f"uci_{name}.{dataset.file_type}"

        # 下載檔案
        filepath = self._download_file(dataset.url, filename, dataset.checksum)

        # 預處理
        if dataset.preprocessing:
            filepath = self._preprocess(filepath, dataset)

        return filepath

    def _preprocess(self, filepath: Path, dataset: DownloadableDataset) -> Path:
        """預處理下載的數據"""
        if dataset.preprocessing == "auto_mpg":
            # Auto MPG 需要特殊處理
            df = pd.read_csv(
                filepath,
                delim_whitespace=True,
                header=None,
                names=dataset.columns,
                na_values="?",
            )
            # 儲存為標準 CSV
            output_path = filepath.with_suffix(".csv")
            df.to_csv(output_path, index=False)
            return output_path

        return filepath

    def download_all(self, exclude: Optional[List[str]] = None) -> List[Path]:
        """下載所有數據集"""
        exclude = exclude or []
        paths = []

        for name in self.DATASETS:
            if name in exclude:
                continue
            try:
                path = self.download(name)
                paths.append(path)
            except Exception as e:
                logger.error(f"Failed to download {name}: {e}")

        return paths


class KaggleDownloader(BaseDownloader):
    """Kaggle 數據集下載器

    需要設定 KAGGLE_USERNAME 和 KAGGLE_KEY 環境變數，
    或在 ~/.kaggle/kaggle.json 中設定認證資訊。
    """

    # 預定義的 Kaggle 數據集
    DATASETS = {
        "titanic": DownloadableDataset(
            name="titanic",
            url="competitions/titanic",  # Kaggle API path
            description="Titanic survival prediction",
            file_type="csv",
            tags=["classification", "categorical"],
        ),
        "house_prices": DownloadableDataset(
            name="house_prices",
            url="competitions/house-prices-advanced-regression-techniques",
            description="House prices prediction",
            file_type="csv",
            tags=["regression", "multi_variate"],
        ),
        "store_sales": DownloadableDataset(
            name="store_sales",
            url="competitions/store-sales-time-series-forecasting",
            description="Store sales time series forecasting",
            file_type="csv",
            tags=["time_series", "forecasting"],
        ),
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._kaggle_api = None

    def _get_kaggle_api(self):
        """取得 Kaggle API 客戶端"""
        if self._kaggle_api is None:
            try:
                from kaggle.api.kaggle_api_extended import KaggleApi

                self._kaggle_api = KaggleApi()
                self._kaggle_api.authenticate()
            except ImportError:
                raise ImportError(
                    "kaggle package required. Install with: pip install kaggle"
                )
            except Exception as e:
                raise RuntimeError(f"Kaggle authentication failed: {e}")

        return self._kaggle_api

    def list_datasets(self) -> List[DownloadableDataset]:
        """列出可用的 Kaggle 數據集"""
        return list(self.DATASETS.values())

    def download(self, name: str) -> Path:
        """下載 Kaggle 數據集"""
        if name not in self.DATASETS:
            raise KeyError(f"Unknown Kaggle dataset: {name}")

        dataset = self.DATASETS[name]
        api = self._get_kaggle_api()

        # 確定下載目錄
        download_dir = self.cache_dir / f"kaggle_{name}"
        download_dir.mkdir(parents=True, exist_ok=True)

        # 判斷是競賽還是數據集
        if dataset.url.startswith("competitions/"):
            competition = dataset.url.replace("competitions/", "")
            api.competition_download_files(competition, path=download_dir)
        else:
            api.dataset_download_files(dataset.url, path=download_dir, unzip=True)

        # 解壓
        for zip_file in download_dir.glob("*.zip"):
            self._extract_zip(zip_file, download_dir)

        logger.info(f"Downloaded Kaggle dataset to: {download_dir}")
        return download_dir

    def download_all(self, exclude: Optional[List[str]] = None) -> List[Path]:
        """下載所有數據集"""
        exclude = exclude or []
        paths = []

        for name in self.DATASETS:
            if name in exclude:
                continue
            try:
                path = self.download(name)
                paths.append(path)
            except Exception as e:
                logger.error(f"Failed to download {name}: {e}")

        return paths


class BuiltinDatasetDownloader(BaseDownloader):
    """內建小型數據集下載器

    這些數據集可以直接從程式碼生成，不需要網路連接。
    """

    DATASETS = {
        "sample_sales": DownloadableDataset(
            name="sample_sales",
            url="builtin",
            description="Sample sales data for bar charts",
            tags=["categorical", "sample"],
        ),
        "sample_stock": DownloadableDataset(
            name="sample_stock",
            url="builtin",
            description="Sample stock price data for line charts",
            tags=["time_series", "sample"],
        ),
        "sample_scatter": DownloadableDataset(
            name="sample_scatter",
            url="builtin",
            description="Sample scatter plot data",
            tags=["correlation", "sample"],
        ),
        "sample_pie": DownloadableDataset(
            name="sample_pie",
            url="builtin",
            description="Sample pie chart data",
            tags=["proportion", "sample"],
        ),
    }

    def list_datasets(self) -> List[DownloadableDataset]:
        """列出內建數據集"""
        return list(self.DATASETS.values())

    def download(self, name: str) -> Path:
        """生成內建數據集"""
        if name not in self.DATASETS:
            raise KeyError(f"Unknown builtin dataset: {name}")

        generators = {
            "sample_sales": self._generate_sales,
            "sample_stock": self._generate_stock,
            "sample_scatter": self._generate_scatter,
            "sample_pie": self._generate_pie,
        }

        generator = generators.get(name)
        if not generator:
            raise ValueError(f"No generator for: {name}")

        df = generator()
        filepath = self.cache_dir / f"{name}.csv"
        df.to_csv(filepath, index=False)

        logger.info(f"Generated builtin dataset: {filepath}")
        return filepath

    def _generate_sales(self) -> pd.DataFrame:
        """生成銷售數據"""
        import numpy as np

        products = ["Product A", "Product B", "Product C", "Product D", "Product E"]
        regions = ["North", "South", "East", "West"]

        data = []
        np.random.seed(42)

        for product in products:
            for region in regions:
                sales = np.random.randint(10000, 100000)
                profit = sales * np.random.uniform(0.1, 0.3)
                data.append(
                    {
                        "product": product,
                        "region": region,
                        "sales": sales,
                        "profit": round(profit, 2),
                    }
                )

        return pd.DataFrame(data)

    def _generate_stock(self) -> pd.DataFrame:
        """生成股票數據"""
        import numpy as np

        np.random.seed(42)
        dates = pd.date_range(start="2023-01-01", periods=252, freq="B")  # 一年的交易日

        # 模擬股價隨機遊走
        returns = np.random.normal(0.0005, 0.02, 252)
        price = 100 * np.cumprod(1 + returns)

        return pd.DataFrame(
            {
                "date": dates,
                "price": price.round(2),
                "volume": np.random.randint(1000000, 10000000, 252),
            }
        )

    def _generate_scatter(self) -> pd.DataFrame:
        """生成散點數據"""
        import numpy as np

        np.random.seed(42)
        n = 100

        # 生成有相關性的數據
        x = np.random.uniform(0, 100, n)
        noise = np.random.normal(0, 10, n)
        y = 0.8 * x + 20 + noise

        return pd.DataFrame(
            {
                "x": x.round(2),
                "y": y.round(2),
                "category": np.random.choice(["A", "B", "C"], n),
            }
        )

    def _generate_pie(self) -> pd.DataFrame:
        """生成圓餅圖數據"""
        return pd.DataFrame(
            {
                "category": [
                    "Category A",
                    "Category B",
                    "Category C",
                    "Category D",
                    "Other",
                ],
                "value": [35, 25, 20, 12, 8],
            }
        )


class DatasetDownloadManager:
    """數據集下載管理器

    整合多個下載器，提供統一介面。
    """

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or Path("data/raw")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._downloaders = {
            "uci": UCIDownloader(cache_dir=self.cache_dir),
            "kaggle": KaggleDownloader(cache_dir=self.cache_dir),
            "builtin": BuiltinDatasetDownloader(cache_dir=self.cache_dir),
        }

    def list_all(self) -> Dict[str, List[DownloadableDataset]]:
        """列出所有來源的數據集"""
        return {
            source: downloader.list_datasets()
            for source, downloader in self._downloaders.items()
        }

    def download(self, name: str, source: Optional[str] = None) -> Path:
        """
        下載數據集

        Args:
            name: 數據集名稱
            source: 數據來源 (uci, kaggle, builtin)，如果不指定會自動搜尋

        Returns:
            下載檔案的路徑
        """
        if source:
            if source not in self._downloaders:
                raise ValueError(f"Unknown source: {source}")
            return self._downloaders[source].download(name)

        # 自動搜尋
        for _source_name, downloader in self._downloaders.items():
            try:
                datasets = {d.name: d for d in downloader.list_datasets()}
                if name in datasets:
                    return downloader.download(name)
            except Exception:
                continue

        raise KeyError(f"Dataset '{name}' not found in any source")

    def download_recommended(self) -> List[Path]:
        """下載推薦的基礎數據集"""
        recommended = [
            # 內建數據
            ("builtin", "sample_sales"),
            ("builtin", "sample_stock"),
            ("builtin", "sample_scatter"),
            ("builtin", "sample_pie"),
            # UCI 數據
            ("uci", "iris"),
            ("uci", "wine"),
        ]

        paths = []
        for source, name in recommended:
            try:
                path = self.download(name, source)
                paths.append(path)
            except Exception as e:
                logger.warning(f"Failed to download {source}/{name}: {e}")

        return paths


# 便利函數
def download_dataset(name: str, source: Optional[str] = None) -> Path:
    """便利函數：下載數據集"""
    manager = DatasetDownloadManager()
    return manager.download(name, source)


def download_recommended_datasets() -> List[Path]:
    """便利函數：下載推薦數據集"""
    manager = DatasetDownloadManager()
    return manager.download_recommended()


def list_downloadable_datasets() -> Dict[str, List[str]]:
    """便利函數：列出可下載的數據集"""
    manager = DatasetDownloadManager()
    all_datasets = manager.list_all()
    return {
        source: [d.name for d in datasets] for source, datasets in all_datasets.items()
    }

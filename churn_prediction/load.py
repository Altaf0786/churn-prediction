from pathlib import Path
from helpercode.data_ingestion import DataIngestorFactory

ROOT_DIR = Path(__file__).resolve().parents[1]


def load_data():

    s3_uri = "s3://dvc-data-versioning-prectice/data/raw/WA_Fn-UseC_-Telco-Customer-.csv"

    output_dir = ROOT_DIR / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Starting S3 data ingestion...")

    ingestor, local_path = DataIngestorFactory.from_path(s3_uri)

    dataframes = ingestor.ingest(local_path)

    ingestor.save(dataframes, output_dir)

    for name, df in dataframes.items():
        print(f"Dataset: {name}")
        print(f"Shape: {df.shape}")
        print(df.head())

    print("Data ingestion completed!")


if __name__ == "__main__":
    load_data()
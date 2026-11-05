"""
시장 데이터 수집 (증분 업데이트).
- 대상: ^SOX(지수), SOXX, SOXL(3배 ETF), ^VIX
- 저장: data/<티커>.csv  (Date, Open, High, Low, Close, Volume)
- Close는 수정주가(auto_adjust=True). 레버리지 ETF는 분할이 잦아 수정주가 필수.
- 이미 파일이 있으면 마지막 날짜 이후(겹침 5일)만 받아 병합한다.

사용: python3 fetch_data.py            # 전체 갱신
      python3 fetch_data.py ^SOX SOXL  # 일부만
yfinance는 비공식 API라 차단/형식 변경 위험이 있으므로 원본은 반드시 CSV로 남긴다.
"""
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent / "data"
TICKERS = ["^SOX", "SOXX", "SOXL", "^VIX", "^IRX",          # ^IRX: 13주 T-bill 금리(%), 조달비용 계산용
           "^NDX", "QQQ", "TQQQ", "^SP500TR", "SPY", "SPXL"]   # 나스닥100 / S&P500(총수익) 검증용
START = "1995-01-01"      # ^SOX는 1994년부터. 2000~2002, 2008 급락장 포함이 목적
START_OVERRIDE = {"^NDX": "1985-10-01", "^SP500TR": "1988-01-01", "^IRX": "1985-01-01"}   # 더 긴 역사가 필요한 지수
OVERLAP_DAYS = 5          # 증분 시 겹쳐 받아 수정주가 갱신분을 반영


def csv_path(ticker: str) -> Path:
    return DATA_DIR / f"{ticker.lstrip('^')}.csv"


def download(ticker: str, start: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"{ticker}: 빈 응답 (차단/티커 오류 가능)")
    if isinstance(df.columns, pd.MultiIndex):       # yfinance가 (필드, 티커) 멀티인덱스로 줄 때
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    return df.dropna(subset=["Close"])


def update(ticker: str) -> None:
    path = csv_path(ticker)
    if path.exists():
        old = pd.read_csv(path, index_col="Date", parse_dates=True)
        start = (old.index.max() - pd.Timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d")
        new = download(ticker, start)
        df = pd.concat([old[old.index < new.index.min()], new])   # 겹친 구간은 새 값으로 교체
    else:
        df = download(ticker, START_OVERRIDE.get(ticker, START))
    df = df[~df.index.duplicated(keep="last")].sort_index()
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(path)
    print(f"{ticker:6s} {df.index.min().date()} ~ {df.index.max().date()}  {len(df):6d}행 -> {path.name}")


if __name__ == "__main__":
    for t in (sys.argv[1:] or TICKERS):
        try:
            update(t)
        except Exception as e:           # 한 티커 실패가 나머지를 막지 않도록
            print(f"{t}: 실패 - {e}")

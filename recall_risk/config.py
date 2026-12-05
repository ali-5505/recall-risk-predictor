"""All tunable settings in one place."""

# 0-based column positions in NHTSA's tab-delimited complaints flat file (see CMPL.txt)
COMPLAINT_COLS = {
    "odino": 1,
    "make": 3,
    "model": 4,
    "year": 5,
    "crash": 6,
    "fire": 8,
    "injured": 9,
    "deaths": 10,
    "component": 11,
    "received": 16,
    "prod_type": 45,
}

# 0-based column positions in NHTSA's tab-delimited recalls flat file (see RCL.txt)
RECALL_COLS = {
    "campno": 1,
    "make": 2,
    "model": 3,
    "year": 4,
    "component": 6,
    "rcl_type": 10,
    "rcdate": 15,
}

# Scope: modern vehicles only, which keeps memory reasonable on a laptop
START_MODEL_YEAR = 2005
START_RECEIVED_YEAR = 2006

# A vehicle/component needs at least this many complaints in total to be tracked
MIN_TOTAL_COMPLAINTS = 5

# Spike detector search grid (tuned on older years, then frozen for the test years)
SPIKE_MIN_COUNTS = [3, 5, 8]
SPIKE_RATIOS = [2.0, 3.0, 5.0]

# An alert counts if it fires within this many months before the recall
LOOKBACK_MONTHS = 24
# Alerts within this many months after a recall on the same vehicle are recall-news noise
POST_RECALL_QUIET_MONTHS = 12

# Detector periods (by recall date)
TUNE_START, TUNE_END = (2012, 1), (2018, 12)
TEST_START = (2019, 1)

# ML: predict a recall within the next N months
HORIZON_MONTHS = 6
TRAIN_START, TRAIN_END = (2011, 1), (2018, 6)
TEST_MODEL_START = (2019, 7)
NEGATIVE_SAMPLE_RATE = 0.25
TOP_K = 50
RANDOM_STATE = 42


def month_index(year, month):
    # Months as one integer so "6 months later" is just + 6
    return year * 12 + (month - 1)


def month_label(idx):
    return f"{idx // 12}-{idx % 12 + 1:02d}"

"""
============================================================
  MUSIC RECOMMENDATION ENGINE
  Method : ALS (Alternating Least Squares) Collaborative Filtering
           + Artist-based fallback
           + Popularity-based fallback (cold start)
============================================================

HOW TO RUN:
    python recommendation_engine.py

INPUT FILES NEEDED:
    train.csv           -> columns: user_id, song_id, listen_count,
                                    title, release, artist_name, year
    recommendations.csv -> NO HEADER, just user_ids one per line

OUTPUT:
    recommendations.csv -> filled with up to 10 song recommendations
                           format: user_id,song1,song2,...,song10
                           (no header, comma separated)
============================================================
"""

import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# STEP 0 — CONFIGURATION
# ============================================================

TRAIN_FILE          = 'train.csv'
RECO_INPUT_FILE     = 'recommendations.csv'
RECO_OUTPUT_FILE    = 'recommendations.csv'

MAX_RECOMMENDATIONS = 10    # At most 10 songs per user
N_FACTORS           = 50    # Number of hidden features ALS learns
                            # Higher = smarter but slower (try 50-200)
ALS_ALPHA           = 40    # Confidence scaling for listen_count
                            # confidence = 1 + alpha * listen_count
N_POPULAR           = 500   # Top N popular songs to use as fallback pool


# ============================================================
# STEP 1 — LOAD DATA
# ============================================================

print("=" * 60)
print("STEP 1: Loading data...")
print("=" * 60)

# Load training data — has column headers
train = pd.read_csv(TRAIN_FILE)

# Load recommendations.csv
# header=None -> first row is NOT a column name, it is actual data
# names=[...]  -> manually assign column name
reco_users = pd.read_csv(RECO_INPUT_FILE, header=None, names=['user_id'])

# Extract the list of users we need to recommend for
target_users = reco_users['user_id'].tolist()

print(f"  Train rows           : {len(train):,}")
print(f"  Unique users         : {train['user_id'].nunique():,}")
print(f"  Unique songs         : {train['song_id'].nunique():,}")
print(f"  Users to recommend   : {len(target_users):,}")
print(f"  Listen count range   : {train['listen_count'].min()} - {train['listen_count'].max()}")
print(f"\n  First 5 target users : {target_users[:5]}")


# ============================================================
# STEP 2 — BUILD HELPER LOOKUPS
# ============================================================

print("\nSTEP 2: Building helper lookups...")

# Songs each user has ALREADY heard — we must NOT recommend these
user_seen_songs = (
    train.groupby('user_id')['song_id']
    .apply(set)
    .to_dict()
)

# Song metadata (title, artist_name, year) — one row per song
song_meta = (
    train.drop_duplicates('song_id')
    .set_index('song_id')[['title', 'artist_name', 'year']]
)

# Artist -> set of all song_ids by that artist
artist_songs = (
    train.groupby('artist_name')['song_id']
    .apply(set)
    .to_dict()
)

# User -> list of their top artists ordered by total listen_count
user_top_artists = (
    train.groupby(['user_id', 'artist_name'])['listen_count']
    .sum()
    .reset_index()
    .sort_values('listen_count', ascending=False)
    .groupby('user_id')['artist_name']
    .apply(list)
    .to_dict()
)

# Global popularity — songs ranked by total listen_count across all users
song_popularity = (
    train.groupby('song_id')['listen_count']
    .sum()
    .sort_values(ascending=False)
)
popular_songs = song_popularity.index.tolist()[:N_POPULAR]

print(f"  Unique artists     : {train['artist_name'].nunique():,}")
print(f"  Popular pool size  : {len(popular_songs)}")


# ============================================================
# STEP 3 — ENCODE USER & SONG IDs TO INTEGERS
# ============================================================
# Sparse matrices need integer row/col indices, not string IDs

print("\nSTEP 3: Encoding IDs to integers...")

all_users = train['user_id'].unique().tolist()
all_songs = train['song_id'].unique().tolist()

# String ID -> integer index
user_to_idx = {u: i for i, u in enumerate(all_users)}
song_to_idx = {s: i for i, s in enumerate(all_songs)}

# Integer index -> string ID (reverse mapping)
idx_to_user = {i: u for u, i in user_to_idx.items()}
idx_to_song = {i: s for s, i in song_to_idx.items()}

n_users = len(all_users)
n_songs = len(all_songs)

print(f"  Matrix shape       : {n_users} users x {n_songs} songs")


# ============================================================
# STEP 4 — BUILD SPARSE MATRIX WITH CONFIDENCE WEIGHTS
# ============================================================
#
# We build a User x Song matrix where:
#   rows             = user index (which row in the matrix)
#   cols             = song index (which column in the matrix)
#   confidence_value = 1 + alpha * listen_count
#
# NOTE: rows does NOT mean unique rows!
#   Same user can appear in rows multiple times
#   because one user listens to many songs.
#   Each entry in rows/cols/values = one cell to fill in the matrix.
#
# Why confidence?
#   A song played 50 times is far more trustworthy than
#   a song played once. The formula amplifies that trust.
#
# We use CSR (Compressed Sparse Row) format because:
#   - Most cells are 0 (very sparse data)
#   - CSR only stores non-zero values (saves huge memory)

print("\nSTEP 4: Building sparse confidence matrix...")

rows              = train['user_id'].map(user_to_idx).values
cols              = train['song_id'].map(song_to_idx).values
confidence_values = (1 + ALS_ALPHA * train['listen_count']).values

user_song_matrix = csr_matrix(
    (confidence_values, (rows, cols)),
    shape=(n_users, n_songs)
)

sparsity = 1 - (user_song_matrix.nnz / (n_users * n_songs))
print(f"  Non-zero entries   : {user_song_matrix.nnz:,}")
print(f"  Matrix sparsity    : {sparsity:.4%}  (expected to be very high)")


# ============================================================
# STEP 5 — TRAIN ALS MODEL USING SVD
# ============================================================
#
# SVD decomposes the big User x Song matrix into:
#
#   U  (users  x N_FACTORS)  — each user's hidden taste vector
#   S  (N_FACTORS,)           — strength of each hidden feature
#   Vt (N_FACTORS x songs)   — each song's hidden feature vector
#
# To predict how much user X will like song Y:
#   score = dot_product(user_X_vector, song_Y_vector)
#
# The model learns these vectors automatically from listen_count data.

print(f"\nSTEP 5: Training ALS model (SVD with {N_FACTORS} factors)...")
print("  This may take a moment for large datasets...")

U, S, Vt = svds(user_song_matrix.astype(float), k=N_FACTORS)

# Scale user vectors by singular values
U_scaled     = U * S           # Shape: (n_users, N_FACTORS)
Song_vectors = Vt.T            # Shape: (n_songs, N_FACTORS)

print(f"  User vectors shape : {U_scaled.shape}")
print(f"  Song vectors shape : {Song_vectors.shape}")
print("  Model trained successfully!")


# ============================================================
# STEP 6 — RECOMMENDATION FUNCTIONS
# ============================================================

def recommend_als(user_id, n=MAX_RECOMMENDATIONS):
    """
    ALS-based recommendation.

    Scores all songs using dot product of:
        user vector (what this user likes) x song vectors (what each song is)

    Returns top-n song_ids the user has NOT heard yet.
    """
    if user_id not in user_to_idx:
        return []                           # User not in training data

    user_idx = user_to_idx[user_id]
    user_vec = U_scaled[user_idx]           # This user's taste vector

    # Score ALL songs at once — very fast matrix multiplication
    scores = Song_vectors.dot(user_vec)     # Shape: (n_songs,)

    # Sort songs by score, highest first
    ranked_indices = np.argsort(scores)[::-1]

    # Filter out songs the user has already heard
    seen = user_seen_songs.get(user_id, set())
    recommendations = []

    for idx in ranked_indices:
        song_id = idx_to_song[idx]
        if song_id not in seen:
            recommendations.append(song_id)
        if len(recommendations) >= n:
            break

    return recommendations


def recommend_by_artist(user_id, n=MAX_RECOMMENDATIONS):
    """
    Artist-based fallback.

    Finds songs by the user's favourite artists that they haven't heard.
    Used when ALS gives fewer than 10 results.
    """
    seen        = user_seen_songs.get(user_id, set())
    top_artists = user_top_artists.get(user_id, [])
    recommendations = []
    added = set()

    for artist in top_artists:
        for song_id in artist_songs.get(artist, set()):
            if song_id not in seen and song_id not in added:
                recommendations.append(song_id)
                added.add(song_id)
        if len(recommendations) >= n:
            break

    return recommendations[:n]


def recommend_popular(user_id, n=MAX_RECOMMENDATIONS):
    """
    Popularity-based fallback (cold start).

    Recommends globally popular songs the user hasn't heard.
    Used when we have NO data about the user at all.
    """
    seen = user_seen_songs.get(user_id, set())
    return [s for s in popular_songs if s not in seen][:n]


def get_recommendations(user_id):
    """
    MASTER FUNCTION — 3 layer fallback system:

    Layer 1: ALS model    -> best quality, needs user history in train
    Layer 2: Artist match -> medium quality, needs some user history
    Layer 3: Popularity   -> always works, even for brand new users

    Each layer fills the gap left by the previous one.
    Guarantees every user gets at least 1 recommendation.
    """
    recommendations = []
    added = set()

    # --- Layer 1: ALS ---
    als_recs = recommend_als(user_id, n=MAX_RECOMMENDATIONS)
    for s in als_recs:
        if s not in added:
            recommendations.append(s)
            added.add(s)

    # --- Layer 2: Artist fallback (if ALS gave fewer than 10) ---
    if len(recommendations) < MAX_RECOMMENDATIONS:
        artist_recs = recommend_by_artist(user_id, n=MAX_RECOMMENDATIONS)
        for s in artist_recs:
            if s not in added:
                recommendations.append(s)
                added.add(s)
            if len(recommendations) >= MAX_RECOMMENDATIONS:
                break

    # --- Layer 3: Popularity fallback (if still fewer than 10) ---
    if len(recommendations) < MAX_RECOMMENDATIONS:
        popular_recs = recommend_popular(user_id, n=MAX_RECOMMENDATIONS)
        for s in popular_recs:
            if s not in added:
                recommendations.append(s)
                added.add(s)
            if len(recommendations) >= MAX_RECOMMENDATIONS:
                break

    return recommendations[:MAX_RECOMMENDATIONS]


# ============================================================
# STEP 7 — GENERATE RECOMMENDATIONS FOR ALL TARGET USERS
# ============================================================

print(f"\nSTEP 6: Generating recommendations for {len(target_users)} users...")

results          = []
cold_start_count = 0
als_count        = 0

for i, user_id in enumerate(target_users):

    recs = get_recommendations(user_id)

    # Absolute safety net — every user MUST have at least 1 recommendation
    # If somehow all layers failed, use raw popular songs
    if len(recs) == 0:
        recs = popular_songs[:MAX_RECOMMENDATIONS]

    # Track stats
    if user_id not in user_to_idx:
        cold_start_count += 1
    else:
        als_count += 1

    results.append({
        'user_id'         : user_id,
        'recommendations' : recs
    })

    # Progress update every 10 users (suits small 30 user datasets)
    if (i + 1) % 10 == 0 or (i + 1) == len(target_users):
        print(f"  Processed {i+1:,} / {len(target_users):,} users...")

print(f"\n  ALS recommendations    : {als_count:,} users")
print(f"  Cold start (new users) : {cold_start_count:,} users")


# ============================================================
# STEP 8 — VALIDATE RECOMMENDATIONS
# ============================================================

print("\nSTEP 7: Validating recommendations...")

zero_reco_count = 0
overlap_count   = 0

for r in results:
    uid  = r['user_id']
    recs = r['recommendations']
    seen = user_seen_songs.get(uid, set())

    # Check 1: every user must have at least 1 recommendation
    if len(recs) == 0:
        zero_reco_count += 1
        print(f"  WARNING: {uid} has 0 recommendations!")

    # Check 2: no recommended song should already be in user's history
    overlap = set(recs) & seen
    if overlap:
        overlap_count += 1
        print(f"  WARNING: {uid} has {len(overlap)} songs overlapping with their history!")

if zero_reco_count == 0 and overlap_count == 0:
    print("  All validations passed!")
    print(f"  Every user has between 1 and {MAX_RECOMMENDATIONS} unique recommendations.")
else:
    print(f"  Issues found — zero_reco: {zero_reco_count}, overlaps: {overlap_count}")


# ============================================================
# STEP 9 — WRITE OUTPUT FILE
# ============================================================
#
# Output format (NO header, comma separated):
#   user_id,song1,song2,song3,...,song10
#   user_id,song1,song2,...
#
# header=False -> do NOT write column names as first row
# index=False  -> do NOT write pandas row numbers

print(f"\nSTEP 8: Writing output to '{RECO_OUTPUT_FILE}'...")

output_rows = []
for r in results:
    # Each output row = [user_id, song1, song2, ..., song10]
    row = [r['user_id']] + r['recommendations']
    output_rows.append(row)

# Build dataframe — no named columns needed since we write without header
output_df = pd.DataFrame(output_rows)

# Write CSV with NO header and NO index
# Final format: user_id,song1,song2,...,song10
output_df.to_csv(RECO_OUTPUT_FILE, index=False, header=False)

avg_recs = sum(len(r['recommendations']) for r in results) / len(results)

print(f"  Done! Written {len(output_df)} rows.")
print(f"  Average recommendations per user : {avg_recs:.1f}")

print("\n" + "=" * 60)
print("COMPLETE! Your recommendations.csv is ready.")
print("=" * 60)

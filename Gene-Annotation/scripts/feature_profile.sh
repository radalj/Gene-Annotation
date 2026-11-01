# Shared paths and Python arguments; sourced after PROJECT_DIR is resolved.
FEATURE_PROFILE="${FEATURE_PROFILE:-clinvar}"
case "$FEATURE_PROFILE" in
    clinvar)
        INPUT_DIR="${CADD_DATA_DIR:-${CADD_PCA_DIR:-$HOME/datasets/cadd_pca}}"
        FEATURE_ARGS=(--feature-profile clinvar --pca)
        INPUT_PATTERN='*_pca.parquet'
        PROFILE_SUFFIX=''
        ;;
    screen)
        INPUT_DIR="${CADD_DATA_DIR:-${CADD_INPUT_DIR:-$HOME/datasets/cadd}}"
        FEATURE_ARGS=(--feature-profile screen)
        INPUT_PATTERN='*.parquet'
        PROFILE_SUFFIX='/screen'
        ;;
    *) echo 'FEATURE_PROFILE must be clinvar or screen' >&2; exit 2 ;;
esac
MODEL_PREFIX="${CADD_MODEL_PREFIX:-$(basename "$INPUT_DIR")}"
KMEANS_MODEL_PATH="${KMEANS_MODEL_DIR:-$PROJECT_DIR/models/Kmeans$PROFILE_SUFFIX}"
KMEANS_TOKEN_PATH="${KMEANS_TOKEN_DIR:-$PROJECT_DIR/tokens/Kmeans$PROFILE_SUFFIX}"
VQVAE_MODEL_PATH="${VQVAE_MODEL_DIR:-$PROJECT_DIR/models/VQVAE$PROFILE_SUFFIX}"
VQVAE_TOKEN_PATH="${VQVAE_TOKEN_DIR:-$PROJECT_DIR/tokens/VQVAE$PROFILE_SUFFIX}"
echo "Feature profile: $FEATURE_PROFILE; input: $INPUT_DIR"

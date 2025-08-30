SCENE_DIR="../storage/data/360_v2"
RESULT_DIR="results/beta_benchmark"
# SCENE_LIST="garden bicycle stump bonsai counter kitchen room"
SCENE_LIST="bonsai"
CAP_MAX=1000000

for SCENE in $SCENE_LIST;
do
    if [ "$SCENE" = "bonsai" ] || [ "$SCENE" = "counter" ] || [ "$SCENE" = "kitchen" ] || [ "$SCENE" = "room" ]; then
        DATA_FACTOR=2
    else
        DATA_FACTOR=4
    fi
    echo "Running $SCENE"

    CUDA_VISIBLE_DEVICES=7 python train.py --disable_viewer -r $DATA_FACTOR \
        --cap_max $CAP_MAX \
        -s $SCENE_DIR/$SCENE/ \
        -m $RESULT_DIR/$SCENE/8/ \
        --iterations 30000 \
	--eval \
        --no-compress \
	--sb_number 8
	   # CUDA_VISIBLE_DEVICES=7 python eval.py \
	   #     -m $RESULT_DIR/$SCENE/ \
	   #     -s $SCENE_DIR/$SCENE/ \
	   # 	--iteration 30000 \
	   # 	-r $DATA_FACTOR
done

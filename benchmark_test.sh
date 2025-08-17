SCENE_DIR="../storage/data/360_v2"
RESULT_DIR="results/benchmark_mcmc_1M_test"
SCENE_LIST="garden bicycle stump bonsai counter kitchen room" 
CAP_MAX=500000

for SCENE in $SCENE_LIST;
do
    if [ "$SCENE" = "bonsai" ] || [ "$SCENE" = "counter" ] || [ "$SCENE" = "kitchen" ] || [ "$SCENE" = "room" ]; then
        DATA_FACTOR=4
    else
        DATA_FACTOR=8
    fi
    echo "Running $SCENE"

    CUDA_VISIBLE_DEVICES=7 python train.py --disable_viewer -r $DATA_FACTOR \
        --cap_max $CAP_MAX \
        -s $SCENE_DIR/$SCENE/ \
        -m $RESULT_DIR/$SCENE/ \
        --iterations 3000 \
        --no-compress \

    CUDA_VISIBLE_DEVICES=7 python eval.py \
        -m $RESULT_DIR/$SCENE/ \
        -s $SCENE_DIR/$SCENE/ \
	    --iteration 3000 \
    	-r $DATA_FACTOR
done

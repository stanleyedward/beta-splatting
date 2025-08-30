SCENE_DIR="../storage/data/nerf_synthetic"
RESULT_DIR="results/beta_benchmark/synthetic/half_res"
SCENE_LIST="ficus hotdog mic chair drums lego materials ship"
CAP_MAX=1000000
SB_NUMBERS="2"
INIT="random"
DATA_FACTOR=2

for SCENE in $SCENE_LIST;
do 
    for SB_NUM in $SB_NUMBERS;
    do
        echo "Running $SCENE with SB_NUM=$SB_NUM with $INIT initializations"

        CUDA_VISIBLE_DEVICES=7 python train.py --disable_viewer \
	        -r $DATA_FACTOR \
            --cap_max $CAP_MAX \
            -s $SCENE_DIR/$SCENE/ \
            -m $RESULT_DIR/$SCENE/ \
            --iterations 30000 \
            --eval \
            --no-compress \
	        --init_type $INIT \
            --sb_number $SB_NUM

        # CUDA_VISIBLE_DEVICES=7 python eval.py \
        #     -m $RESULT_DIR/$SCENE/ \
        #     -s $SCENE_DIR/$SCENE/ \
        # 	--iteration 30000 \
        # 	-r $DATA_FACTOR
    done
done

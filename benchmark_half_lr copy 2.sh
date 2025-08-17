SCENE_DIR="../storage/data/nerf_synthetic"
RESULT_DIR="results/beta_benchmark/synthetic/half_lr"
SCENE_LIST="ficus hotdog mic chair drums lego materials ship"
CAP_MAX=1000000
SB_NUMBERS="4"
INIT="random"
DATA_FACTOR=1

for SCENE in $SCENE_LIST;
do 
    for SB_NUM in $SB_NUMBERS;
    do
        echo "Running $SCENE with SB_NUM=$SB_NUM with $INIT initializations"

        # CUDA_VISIBLE_DEVICES=7 python train.py --disable_viewer \
	    #     -r $DATA_FACTOR \
        #     --cap_max $CAP_MAX \
        #     -s $SCENE_DIR/$SCENE/ \
        #     -m $RESULT_DIR/$SCENE/ \
        #     --iterations 30000 \
        #     --eval \
        #     --no-compress \
	    #     --init_type $INIT \
        #     --sb_number $SB_NUM \
        #     --position_lr_init 0.00008 \
        #     --position_lr_final 0.0000008 \
        #     --sh_lr 0.00125 \
        #     --sb_params_lr 0.00125 \
        #     --opacity_lr 0.025 \
        #     --beta_lr 0.0005 \
        #     --scaling_lr 0.0025 \
        #     --rotation_lr 0.0005 \
        #     --noise_lr 25000 

        CUDA_VISIBLE_DEVICES=7 python eval.py \
            -m $RESULT_DIR/$SCENE/ \
            -s $SCENE_DIR/$SCENE/ \
        	--iteration "best" \
        	-r $DATA_FACTOR \
            --sb_number $SB_NUM 
    done
done


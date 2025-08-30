SCENE_DIR="../storage/data/nerf_synthetic"
RESULT_DIR="results/beta_benchmark/synthetic/specular_detection"
SCENE_LIST="lego drums"
CAP_MAX=1000000
SB_NUMBERS="2"
INIT="random"
DATA_FACTOR=1
SPECULAR="True False"

for SCENE in $SCENE_LIST;
do 
    for SB_NUM in $SB_NUMBERS;
    do
        for SPECULAR_DET in $SPECULAR;
        do
            echo "Running $SCENE with SB_NUM=$SB_NUM with $INIT initializations"

            CUDA_VISIBLE_DEVICES=7 python train.py --disable_viewer \
                -r $DATA_FACTOR \
                --cap_max $CAP_MAX \
                -s $SCENE_DIR/$SCENE/ \
                -m $RESULT_DIR/$SCENE/$SPECULAR_DET \
                --iterations 30000 \
                --eval \
                --no-compress \
                --init_type $INIT \
                --sb_number $SB_NUM \
                --specular_detection $SPECULAR_DET 
                # --position_lr_init 0.00008 \
                # --position_lr_final 0.0000008 \
                # --sh_lr 0.00125 \
                # --sb_params_lr 0.00125 \
                # --opacity_lr 0.025 \
                # --beta_lr 0.0005 \
                # --scaling_lr 0.0025 \
                # --rotation_lr 0.0005 \
                # --noise_lr 25000 \

            CUDA_VISIBLE_DEVICES=7 python eval.py \
                -m $RESULT_DIR/$SCENE/$SPECULAR_DET \
                -s $SCENE_DIR/$SCENE/ \
                --iteration "30000" \
                -r $DATA_FACTOR \
                --sb_number $SB_NUM 
        done
    done
done


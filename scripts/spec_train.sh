CUDA_VISIBLE_DEVICES=7 python train.py -s lego -m output/lego_1M --iterations 30000 --eval \
--cap_max 1000000 --specular_detection True --sb_number 10 --port 8888 --disable_viewer \
            --position_lr_init 0.00008 \
            --position_lr_final 0.0000008 \
            --sh_lr 0.00125 \
            --sb_params_lr 0.00125 \
            --opacity_lr 0.025 \
            --beta_lr 0.0005 \
            --scaling_lr 0.0025 \
            --rotation_lr 0.0005 \
            --noise_lr 25000 
            
CUDA_VISIBLE_DEVICES=7 python eval.py -s lego -m output/lego_1M --iteration "best" -r 1 --sb_number 10
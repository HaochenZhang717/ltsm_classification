
data_paths="../../datasets/water_quality/water_quality.csv"

declare -a pred_len=(133)

for index in "${!pred_len[@]}";
do
  CUDA_VISIBLE_DEVICES=0,1,2,3 python3 anomaly_main_ltsm.py \
  --config "anomaly.json" \
  --data_path ${data_paths} \
  --test_data_path_list ${data_paths} \
  --pred_len ${pred_len[$index]} \
  --output_dir output/ltsm_lr1e-3_loraFalse_down20_freeze0_e2_pred${pred_len[$index]}/,
done
# #TRAIN="../../datasets/creditcard/creditcard.csv"
# TRAIN="../../datasets/water_quality/water_quality.csv"
# #TRAIN="../../datasets/multi-Synthetic/0.csv"


# #TEST="../../datasets/creditcard/creditcard.csv"
# TEST="../../datasets/water_quality/water_quality.csv"
# #TEST="../../datasets/multi-Synthetic/0.csv"

# PROMPT="../../prompt_bank/stat-prompt/prompt_data_normalize_split"

# epoch=4
# downsample_rate=20
# freeze=0
# lr=1e-7


# for seq_len in 133
# do
#     OUTPUT_PATH="output/ltsm_lr${lr}_loraFalse_down${downsample_rate}_freeze${freeze}_e${epoch}_pred${pred_len}_water_quality/"
#     echo "Current OUTPUT_PATH: ${OUTPUT_PATH}"
#     CUDA_VISIBLE_DEVICES=6,7 python3 anomaly_main_ltsm.py \
#     --model LTSM \
#     --model_name_or_path gpt2-medium \
#     --train_epochs ${epoch} \
#     --batch_size 100 \
#     --seq_len ${seq_len} \
#     --gradient_accumulation_steps 64 \
#     --data_path ${TRAIN} \
#     --test_data_path_list ${TEST} \
#     --prompt_data_path ${PROMPT} \
#     --freeze ${freeze} \
#     --learning_rate ${lr} \
#     --downsample_rate ${downsample_rate} \
#     --output_dir ${OUTPUT_PATH}\
#     --eval 0
# done
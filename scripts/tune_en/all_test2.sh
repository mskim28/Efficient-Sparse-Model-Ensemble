for SEED in 2
do
    bash scripts/tune_en/xd_test.sh imagenet ${SEED} 1
    bash scripts/tune_en/xd_test.sh caltech101 ${SEED} 1
    # bash scripts/tune_en/xd_test.sh dtd ${SEED} 1
    bash scripts/tune_en/xd_test.sh eurosat ${SEED} 1
    bash scripts/tune_en/xd_test.sh fgvc_aircraft ${SEED} 1
    bash scripts/tune_en/xd_test.sh food101 ${SEED} 1
    bash scripts/tune_en/xd_test.sh oxford_flowers ${SEED} 1
    bash scripts/tune_en/xd_test.sh oxford_pets ${SEED} 1
    bash scripts/tune_en/xd_test.sh stanford_cars ${SEED} 1
    bash scripts/tune_en/xd_test.sh ucf101 ${SEED} 1
done
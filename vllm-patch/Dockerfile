FROM vllm/vllm-openai:nightly
COPY apply_nvfp4_act_sat.py /tmp/apply_nvfp4_act_sat.py
RUN python3 /tmp/apply_nvfp4_act_sat.py && rm -f /tmp/apply_nvfp4_act_sat.py

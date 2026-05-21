If you want to use notebook with cluster ressources:

1. Start interactive bash session
    ```bash
    srun -K \
      --job-name jn \
      -p RTXA6000,H100,H200 \
      --gpus=1 \
      --mem=48G \
      --container-mounts=/netscratch:/netscratch,/home/$USER:/home/$USER \
      --container-image=/netscratch/enroot/nvcr.io_nvidia_pytorch_23.07-py3.sqsh \
      --container-workdir=$(pwd) \
      --time 02:00:00 \
      --immediate=1000 \
      --pty bash
    ```
2. Start Jupyter Notebook Server
    ```bash
    echo "Jupyter starting at ... http://${HOSTNAME}:8880" && jupyter notebook --ip=0.0.0.0 --port=8880 \
        --allow-root --no-browser --config /home/<user>/.jupyter/jupyter_notebook_config.json \
        --notebook-dir /home/<user>/dev/<project>
    ```
3. Copy the url from the terminal in the following format
    ```bash
    http://${HOSTNAME}:8880/?token=<token>
    ```
4. Add Server as Kernal in VS Code
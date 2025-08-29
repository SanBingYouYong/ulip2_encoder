# As a Server

Core functionalities as a local containerized service at port 8003 by default. 

Additional functionality: compare similarity of two OBJ files at endpoint `/compare_obj`.

Check `ulip2_service.py` and `example_query.py` for details.

Assuming you followed original instruction on main branch and tested the encoding, on this branch now you can build and run the server image with:

`docker build -t ulip2_server .`

`docker run -it --rm --gpus all -p 8003:8003 -v $(pwd)/weights/ulip_models:/app/ULIP/ulip_models ulip2_server`
- remember to wait for the model to load

Ctrl C can interrupt and remove the container or you can run it in -d detached mode

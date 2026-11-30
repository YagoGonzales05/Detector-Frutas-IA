import webbrowser
from werkzeug.serving import make_server
from app import app

if __name__ == "__main__":
    servidor = make_server("127.0.0.1", 0, app, threaded=True)
    url = f"http://127.0.0.1:{servidor.server_port}/"
    print(f"FruitScan está listo. Abre {url}", flush=True)
    webbrowser.open(url)
    servidor.serve_forever()

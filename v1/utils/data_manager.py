from config import Config
from datetime import datetime

class DataSaver:
    @classmethod
    def sign(cls, key, points, path = Config.PATH_SINGS_DATA):
        FileControl.open(f"{path}\{datetime.now().strftime('%Y-%m-%d_%H')}.csv")
        FileControl.write_line(f"{chr(key)}," + ",".join(map(str, points)))
        FileControl.close()
    
    @classmethod
    def valid_sign_key(cls, key):
        return (ord('a') <= key <= ord('z') or
                ord('A') <= key <= ord('Z') or
                ord('0') <= key <= ord('9'))


class FileControl:
    _file = None

    @classmethod
    def open(cls, path, mode="a"):
        if cls._file is not None:
            raise RuntimeError("File already open")
        cls._file = open(path, mode)

    @classmethod
    def write(cls, data):
        if cls._file is None:
            raise RuntimeError("File not open")
        cls._file.write(str(data))

    @classmethod
    def write_line(cls, data):
        cls.write(f"{data}\n")

    @classmethod
    def read(cls, size=-1):
        if cls._file is None:
            raise RuntimeError("File not open")
        return cls._file.read(size)

    @classmethod
    def close(cls):
        if cls._file is not None:
            cls._file.close()
            cls._file = None
class WikifiedError(Exception):
    def __init__(self, code, msg):
        super().__init__(f'{code}: {msg}')

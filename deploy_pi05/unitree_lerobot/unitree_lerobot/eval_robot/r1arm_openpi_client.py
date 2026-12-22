"""OpenPI websocket transport shared by live and offline R1Arm inference."""
from __future__ import annotations

import importlib
import inspect
import os
from pathlib import Path
import sys

_WORKSPACE = Path(__file__).resolve().parents[3]
_LOCAL_CLIENT_SRC = _WORKSPACE / 'openpi-RLT/packages/openpi-client/src'
_LEGACY_CLIENT_SRC = Path(os.environ.get('OPENPI_ROOT',str(_WORKSPACE / 'openpi-RLT'))) / 'packages/openpi-client/src'
CLIENT_SRC = _LOCAL_CLIENT_SRC if _LOCAL_CLIENT_SRC.is_dir() else _LEGACY_CLIENT_SRC


class QSpiPerceptionError(RuntimeError):
    """Expected perception rejection; no actions may be executed."""


class OpenPIConnection:
    """Bounded OpenPI websocket transport using the official numpy codec."""
    def __init__(self, args):
        if args.openpi_client_src is not None:
            sys.path.insert(0, str(args.openpi_client_src.expanduser().resolve()))
        try:
            self.codec = importlib.import_module('openpi_client.msgpack_numpy')
            from websockets.sync.client import connect
        except ImportError as exc:
            raise ImportError('Install openpi-client and websockets>=14, or set --openpi-client-src to packages/openpi-client/src') from exc
        self.timeout = args.request_timeout
        self.packer = self.codec.Packer()
        # websockets >=15 otherwise routes LAN robot traffic through HTTP_PROXY.
        direct = {'proxy': None} if 'proxy' in inspect.signature(connect).parameters else {}
        self.ws = connect(f'ws://{args.policy_host}:{args.policy_port}', compression=None, max_size=16 * 1024 * 1024,
                          open_timeout=args.connect_timeout, close_timeout=2, **direct)
        try:
            self.metadata = self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout=None):
        response = self.ws.recv(timeout=self.timeout if timeout is None else timeout)
        if isinstance(response, str):
            raise RuntimeError(f'OpenPI server error:\n{response}')
        result = self.codec.unpackb(response)
        if not isinstance(result, dict):
            raise ValueError('OpenPI response must be a dictionary')
        if 'qspi_error' in result:
            error = result['qspi_error']
            if not isinstance(error, dict) or not isinstance(error.get('message'), str) or 'actions' in result:
                raise ValueError('Invalid QSpi rejection response')
            raise QSpiPerceptionError(error['message'])
        return result

    def infer(self, obs):
        try:
            self.ws.send(self.packer.pack(obs))
            if obs.get('_qspi_reset') is True and self.metadata.get('qspi_contract'):
                # Initialization emits no actions; execution still uses the configured short timeout.
                return self._receive(timeout=180.)
            return self._receive()
        except Exception:
            # A late reply must never be mistaken for the next request's actions.
            self.close()
            raise

    def close(self):
        self.ws.close()


"""Current-user Windows protection before any X29 event reaches SQLite."""
import base64
import ctypes as c
import json
import os
from pathlib import Path
import subprocess


def check_acl(owner, allowed):
    if owner not in allowed or set(allowed)-{owner,"S-1-5-18","S-1-5-32-544"}:
        raise ValueError("Unapproved ledger access")


def verify_storage(path):
    """Read-only check of the canonical file, sidecars and enclosing directory."""
    script=r"""
    $ErrorActionPreference='Stop'
    $sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    $file=Get-Item -LiteralPath $env:X29_PATH -Force
    $items=@($file.Directory,$file)+@(Get-ChildItem -LiteralPath $file.Directory.FullName -Filter ($file.Name+'-*') -Force)
    foreach($item in $items){
        if($item.Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Unexpected link'}
        $acl=Get-Acl -LiteralPath $item.FullName
        if($acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -ne $sid){throw 'Owner mismatch'}
        $allow=@($acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]) |
            Where-Object AccessControlType -eq Allow | ForEach-Object {$_.IdentityReference.Value})
        ConvertTo-Json -InputObject @($sid,$allow) -Compress
    }
    """
    exe=Path(os.environ["SystemRoot"])/"System32/WindowsPowerShell/v1.0/powershell.exe"
    out=subprocess.run([str(exe),"-NoProfile","-NonInteractive","-Command",script],
                       env={"SystemRoot":os.environ["SystemRoot"],"X29_PATH":str(path)},
                       capture_output=True,check=True,timeout=15)
    rows=out.stdout.splitlines()
    if len(rows)<2:
        raise ValueError("No ACL evidence")
    for row in rows:
        check_acl(*json.loads(row))


class Blob(c.Structure):
    _fields_=[("size",c.c_uint32),("data",c.c_void_p)]


def crypt(raw,protect):
    if os.name!="nt":
        raise ValueError("Windows user protection required")
    memory=c.create_string_buffer(raw)
    source=Blob(len(raw),c.addressof(memory))
    result=Blob()
    call=c.windll.crypt32.CryptProtectData if protect else c.windll.crypt32.CryptUnprotectData
    if not call(c.byref(source),None,None,None,None,1,c.byref(result)):
        raise ValueError("Protected event inaccessible")
    try:
        return c.string_at(result.data,result.size)
    finally:
        c.windll.kernel32.LocalFree(c.c_void_p(result.data))


def seal(value):
    raw=json.dumps(value,allow_nan=False).encode()
    return "DPAPI:"+base64.b64encode(crypt(raw,True)).decode()


def open_event(raw):
    if not raw.startswith("DPAPI:"):
        raise ValueError("Unprotected X29 event")
    return json.loads(crypt(base64.b64decode(raw[6:],validate=True),False))

from pathlib import Path

def absolute_asset_files(tree, base):
    for node in tree.iter():
        value = node.get('file')
        if value and node.tag != 'include':
            node.set('file', str((Path(base) / value).resolve()))

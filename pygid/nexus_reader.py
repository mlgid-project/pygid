import os
import h5py
import numpy as np
import warnings
from dataclasses import dataclass
from pprint import pprint

from . import ExpParams, CoordMaps, Conversion
from .datasaver import (save_smpl_metadata, ensure_group_exists, SampleMetadata,
                        save_exp_metadata, save_single_metadata, ExpMetadata)

@dataclass
class NexusFile:
    """
       Interface for reading, inspecting, and modifying pygid NeXus (HDF5) files.

       This class provides high-level access to converted pygid data stored in
       NeXus-compliant HDF5 files. It supports inspection of file structure,
       loading of Conversion instances, modification of datasets, and extraction
       or overwriting of experimental and sample metadata.

       Parameters
       ----------
       path : str
           Path to the NeXus (HDF5) file.
    """
    path: str

    def __post_init__(self):
        """
        Initialize the NexusFile instance by reading the file structure.
        """
        self.entry_dict = self.read_structure()

    def read_structure(self):
        """
           Read and parse the structure of the NeXus file.

           This method inspects all entries in the HDF5 file and extracts
           information about the stored datasets, including signal type,
           axes, description, and data shape.

           Returns
           -------
           dict
               Dictionary mapping entry names to their metadata, including
               image type, axes, description, and shape.

           Raises
           ------
           ValueError
               If no valid entries are found in the file.
        """
        entry_dict = {}
        with h5py.File(self.path, "r") as root:
            for entry in root:
                try:
                    img_type, axes, description, shape = get_entry_type(root, entry)
                    entry_dict[entry] = {
                        "img_type": img_type.decode() if isinstance(img_type, bytes) else img_type,
                        "axes": [
                                a.decode() if isinstance(a, bytes) else a
                                for a in axes
                                if (a.decode() if isinstance(a, bytes) else a) != "frame_num"
                            ],
                        "description": description,
                        "shape": shape,
                    }
                except (ValueError, KeyError) as e:
                    warnings.warn(f"Skipping entry '{entry}' in {self.path}: {e}")
                    continue

        if not entry_dict:
            raise ValueError("No valid entries found")
        return entry_dict

    def print_file_structure(self):
        """
            Print a representation of the file structure.

            Displays the parsed entry dictionary, including dataset types
            and geometries, for inspection.
        """
        entry_dict = self.entry_dict
        if entry_dict is None:
            return ValueError("File structure was not read")
        print(f"File structure: {self.path}")
        pprint(entry_dict)

    def load_entry(self, entry, frame_num = None):
        """
            Load a pygid.Conversion instance from a given NeXus entry.

            Parameters
            ----------
            entry : str
                Name of the NeXus entry to load.
            frame_num : int, list or None, optional
                Frame index to load or list of int. If None, all frames are loaded.

            Returns
            -------
            pygid.Conversion
                Conversion instance reconstructed from the NeXus file.

            Raises
            ------
            ValueError
                If the specified entry does not exist.
        """
        with h5py.File(self.path, "r") as root:
            if not entry in root:
                raise ValueError(f"Entry {entry} not found")
            entry_info = self.entry_dict.get(entry)
            matrix = load_martix(root[entry], entry_info.get('axes'), frame_num)
            analysis = load_analysis(root[entry], matrix, entry_info.get('img_type'), frame_num)
            return analysis

    def change_smpl_metadata(self, entry, smpl_metadata):
        """
        Overwrite sample metadata for a given entry.

        Parameters
        ----------
        entry : str
            Name of the NeXus entry.
        smpl_metadata : SampleMetadata
            Sample metadata instance to be written.

        Raises
        ------
        ValueError
            If the specified entry does not exist.
        """
        with h5py.File(self.path, "r+") as root:
            if not entry in root:
                raise ValueError(f"Entry {entry} not found")
            if 'sample' in root[entry]:
                del root[f'{entry}/sample']
            ensure_group_exists(root, f'/{entry}/sample', {'NX_class': 'NXsample', 'EX_required': 'true'})
            save_smpl_metadata(root, smpl_metadata, entry)

    def change_exp_metadata(self, entry, exp_metadata):
        """
        Overwrite experimental metadata for a given entry.

        Parameters
        ----------
        entry : str
            Name of the NeXus entry.
        exp_metadata : ExpMetadata
            Experimental metadata instance to be written.

        Raises
        ------
        ValueError
            If the specified entry does not exist.
        """
        exp_metadata.extend_fields = []
        with h5py.File(self.path, "r+") as root:
            if not entry in root:
                raise ValueError(f"Entry {entry} not found")
            save_exp_metadata(root, exp_metadata, entry)

    def get_smpl_metadata(self, entry, path_to_save = None):
        """
        Retrieve sample metadata from a NeXus entry.

        Parameters
        ----------
        entry : str
            Name of the NeXus entry.
        path_to_save : str or None, optional
            If provided, saves the metadata as a YAML file.

        Returns
        -------
        SampleMetadata
            Sample metadata instance reconstructed from the file.

        Raises
        ------
        ValueError
            If the specified entry does not exist.
        """
        with h5py.File(self.path, "r") as root:
            if not entry in root:
                raise ValueError(f"Entry {entry} not found")
            group = root[f'{entry}/sample']
            data = read_group(group)
            smpl_metadata = SampleMetadata(data = data, path_to_save=path_to_save)
            return smpl_metadata

    def get_exp_metadata(self, entry):
        """
        Retrieve experimental metadata from a NeXus entry.

        Parameters
        ----------
        entry : str
            Name of the NeXus entry.

        Returns
        -------
        ExpMetadata
            Experimental metadata instance reconstructed from the file.

        Raises
        ------
        ValueError
            If the specified entry does not exist.
        """
        with h5py.File(self.path, "r") as root:
            if not entry in root:
                raise ValueError(f"Entry {entry} not found")
            filename = self.check_dataset(root, f'/{entry}/data/filename', None)
            start_time = self.check_dataset(root, f'/{entry}/start_time', 'start_time')
            end_time = self.check_dataset(root, f'/{entry}/end_time', 'end_time')
            instrument_name = self.check_dataset(root, f'/{entry}/instrument/name', 'instrument_name')
            source_name = self.check_dataset(root, f'/{entry}/instrument/source/name', 'source_name')
            source_type = self.check_dataset(root, f'/{entry}/instrument/source/type', 'source_type')
            metadata_dict = read_single_group(root[f'/{entry}/instrument'], ['name', 'angle_of_incidence'])
            exp_metadata = ExpMetadata(
                start_time = start_time,
                end_time = end_time,
                source_name = source_name,
                filename = filename,
                instrument_name = instrument_name,
                source_type = source_type,
            )
            for key, value in metadata_dict.items():
                setattr(exp_metadata, key, value)
            return exp_metadata

    def check_dataset(self, root, dataset_root, default):
        if dataset_root in root:
            value = root[dataset_root][()]
            if isinstance(value, np.generic):
                value = value.item()
            # Decode bytes
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            return value
        else:
            return default

    def rename_dataset(self, old_name, new_name):
        """Rename a dataset or group in the HDF5 file."""
        with h5py.File(self.path, "r+") as root:
            if old_name not in root:
                raise ValueError(f"{old_name} not found in the file")
            if new_name in root:
                raise ValueError(f"{new_name} already exists")
            root.move(old_name, new_name)

    def get_dataset(self, data_root, frame_num = None):
        with h5py.File(self.path, "r+") as root:
            if not data_root in root:
                raise ValueError(f"data_root {data_root} not found")
            dset = root[data_root]
            if frame_num is not None:
                return dset[frame_num]
            else:
                return dset[()]


    def create_dataset(self, data_root, data):
        with h5py.File(self.path, "r+") as root:
            if data_root in root:
                del root[data_root]
            root.create_dataset(data_root, data = data)

    def change_dataset(self, data_root, frame_num = None, data = None):
        """
        Modify an existing dataset in the NeXus file.

        Parameters
        ----------
        data_root : str
            Full path to the dataset.
        frame_num : int or None, optional
            Index of the frame to modify. If None, the entire dataset is overwritten.
        data : any
            New data to write.
        """
        with h5py.File(self.path, "r+") as root:
            if not data_root in root:
                raise ValueError(f"data_root {data_root} not found")
            dset = root[data_root]
            if frame_num is None:
                del root[data_root]
                root.create_dataset(data_root, data=data)
            elif isinstance(frame_num, int):
                dset[frame_num] = data
            return

    def delete_dataset(self, data_root):
        """
        Delete a dataset from the NeXus file.

        Parameters
        ----------
        data_root : str
            Full path to the dataset to be deleted.

        Raises
        ------
        ValueError
            If the dataset does not exist.
        """
        with h5py.File(self.path, "r+") as root:
            if not data_root in root:
                raise ValueError(f"data_root {data_root} not found")
            del root[data_root]

    def set_user_info(self, user_information:dict, entry=None):
        """
        Parameters
        ----------
        user_information : dict
            Dictionary of user information. Can include:
                - field_name
                - name
                - role: 'local_contact', 'principal_investigator', or 'proposer'
                - affiliation
                - address
                - telephone_number
                - fax_number
                - email
                - facility_user_id
                - ORCID

        entry : str or None (all entries)
            NXentry group to add the user information to.
        """
        with h5py.File(self.path, "r+") as root:
            if entry is None:
                for e in self.entry_dict:
                    _set_user_information_single_entry(root[e], user_information)
            elif isinstance(entry, str):
                _set_user_information_single_entry(root[entry], user_information)
            else:
                raise TypeError(f"entry {entry} is not a string")

    def set_beamtime_info(self, beamtime_information:dict, entry=None):
        """
        Parameters
        ----------
        beamtime_information : dict
            Dictionary of the beamtime information. Can include:
                - name

        entry : str or None (all entries)
            NXentry group to add the user information to.
        """
        with h5py.File(self.path, "r+") as root:
            if entry is None:
                for e in self.entry_dict:
                    _set_beamtime_information_single_entry(root[f"{e}/instrument/source"], beamtime_information)
            elif isinstance(entry, str):
                _set_beamtime_information_single_entry(root[f"{entry}/instrument/source"], beamtime_information)
            else:
                raise TypeError(f"entry {entry} is not a string")

    def set_techniques_info(self, techniques_info:list, entry=None):
        """
        Parameters
        ----------
        techniques_info : list[dict]
            List of dictionaries of the techniques information. Can include:
                - name
                - pid

        entry : str or None (all entries)
            NXentry group to add the user information to.
        """
        if not isinstance(techniques_info, list):
            raise TypeError(f"techniques_info should be a list")
        if not all(isinstance(d, dict) for d in techniques_info):
            raise TypeError("Each technique must be a dictionary.")
        with h5py.File(self.path, "r+") as root:
            if entry is None:
                for e in self.entry_dict:
                    if 'techniques' in root[f"{e}/instrument"]:
                        del root[f"{e}/instrument/techniques"]
                    h5subgrp = root[f"{e}/instrument"].create_group('techniques')
                    h5subgrp.attrs.update({'NX_class': 'NXnote', 'EX_required': 'true'})
                    _set_techniques_info_single_entry(root[f"{e}/instrument/techniques"], techniques_info)
            elif isinstance(entry, str):
                if 'techniques' in root[f"{entry}/instrument"]:
                    del root[f"{entry}/instrument/techniques"]
                h5subgrp = root[f"{entry}/instrument"].create_group('techniques')
                h5subgrp.attrs.update({'NX_class': 'NXnote', 'EX_required': 'true'})
                _set_techniques_info_single_entry(root[f"{entry}/instrument/techniques"], techniques_info)
            else:
                raise TypeError(f"entry {entry} is not a string")

    def combine_frames(self, entry=None, average_all=False, sum_all=False,
                       number_to_average=None, number_to_sum=None):
        """
        Averages or sums frames already stored in a saved NeXus entry,
        in place (mirrors `Conversion`'s `average_all`/`sum_all`/
        `number_to_average`/`number_to_sum`).

        `frame_num`, `filename`, `frame_ind` and `angle_of_incidence` are
        reduced along with the signal so they stay aligned with it.
        `angle_of_incidence` is always averaged, even under `sum_all`,
        since summing an incidence angle has no physical meaning. Axes
        datasets (`q_xy`, `q_z`, ...) are left untouched. Any
        `data/analysis` group is trimmed to one `frameNNNNN` subgroup per
        combined frame, each emptied of its peak/match results, since
        those no longer correspond to the combined frames.

        Parameters
        ----------
        entry : str or None, optional
            NXentry group to combine. If None, applies to all entries.
        average_all : bool, optional
            Average all frames of the entry into one. Default is False.
        sum_all : bool, optional
            Sum all frames of the entry into one. Default is False.
        number_to_average : int, optional
            Number of consecutive frames to average into one. Default is None.
        number_to_sum : int, optional
            Number of consecutive frames to sum into one. Default is None.

        Raises
        ------
        ValueError
            If the entry does not exist, options conflict, or none is given.
        """
        number_to_combine = _check_combine_keys(average_all, sum_all, number_to_average, number_to_sum)
        op = 'sum' if (sum_all or number_to_sum) else 'mean'

        if entry is None:
            entries = list(self.entry_dict)
        elif isinstance(entry, str):
            entries = [entry]
        else:
            raise TypeError(f"entry {entry} is not a string")

        with h5py.File(self.path, "r+") as root:
            for e in entries:
                if e not in root:
                    raise ValueError(f"Entry {e} not found")
                self._combine_single_entry(root, e, op, average_all, sum_all, number_to_combine)

        _repack_h5_file(self.path)
        self.entry_dict = self.read_structure()

    def _combine_single_entry(self, root, entry, op, average_all, sum_all, number_to_combine):
        data_group = root[f"{entry}/data"]
        img_type = self.entry_dict[entry]['img_type']
        n_frames = data_group[img_type].shape[0]

        blocks = _build_combine_blocks(n_frames, average_all, sum_all, number_to_combine)

        _combine_dataset_blocks(data_group, img_type, blocks, op, resizable=True)

        if 'frame_ind' in data_group:
            del data_group['frame_ind']
            data_group.create_dataset('frame_ind', data=np.arange(len(blocks), dtype=np.float32), maxshape=(None,))

        for name in ('frame_num', 'filename'):
            if name in data_group:
                _combine_dataset_blocks(data_group, name, blocks, 'first')

        instrument_group = root[f"{entry}/instrument"]
        if 'angle_of_incidence' in instrument_group:
            _combine_dataset_blocks(instrument_group, 'angle_of_incidence', blocks, 'mean')

        analysis_path = f"{entry}/data/analysis"
        if analysis_path in root:
            _clear_stale_analysis_frames(root[analysis_path], len(blocks))

    def delete_peaks(self, entry=None, frame=None, type=None):
        """
        Deletes peak-detection/fitting/matching results from
        `data/analysis/frameNNNNN` groups, in place.

        Parameters
        ----------
        entry : str or None, optional
            NXentry group to delete peaks from. If None, applies to all entries.
        frame : int, list or None, optional
            Frame index (or list of indices) to delete peaks from. If None,
            applies to every frame.
        type : {'detected', 'fitted', 'matched_segments', 'matched_rings'}
            Which results to delete:
                - 'detected': `detected_peaks` (mlgidDETECT)
                - 'fitted': `fitted_peaks` and `fitted_peaks_errors` (pygidFIT)
                - 'matched_segments': all `matched_segments_*` datasets (mlgidMATCH)
                - 'matched_rings': all `matched_rings_*` datasets (mlgidMATCH)

        Raises
        ------
        ValueError
            If the entry does not exist or type is not one of the above.
        """
        fixed_field_names = {
            'detected': ['detected_peaks'],
            'fitted': ['fitted_peaks', 'fitted_peaks_errors'],
        }
        if type not in fixed_field_names and type not in ('matched_segments', 'matched_rings'):
            raise ValueError(
                "type must be one of 'detected', 'fitted', 'matched_segments', 'matched_rings', "
                f"got {type!r}"
            )

        if entry is None:
            entries = list(self.entry_dict)
        elif isinstance(entry, str):
            entries = [entry]
        else:
            raise TypeError(f"entry {entry} is not a string")

        if frame is None:
            wanted_frame_names = None
        elif isinstance(frame, int):
            wanted_frame_names = {f"frame{str(frame).zfill(5)}"}
        elif isinstance(frame, (list, np.ndarray)):
            wanted_frame_names = {f"frame{str(i).zfill(5)}" for i in frame}
        else:
            raise TypeError("frame must be int, list or None")

        with h5py.File(self.path, "r+") as root:
            for e in entries:
                if e not in root:
                    raise ValueError(f"Entry {e} not found")
                analysis_path = f"{e}/data/analysis"
                if analysis_path not in root:
                    continue
                self._delete_peaks_single_entry(root[analysis_path], wanted_frame_names, type, fixed_field_names)

    def _delete_peaks_single_entry(self, analysis_group, wanted_frame_names, type, fixed_field_names):
        frame_names = sorted(
            name for name in analysis_group
            if name.startswith('frame') and isinstance(analysis_group[name], h5py.Group)
        )
        if wanted_frame_names is not None:
            frame_names = [name for name in frame_names if name in wanted_frame_names]

        for name in frame_names:
            frame_group = analysis_group[name]
            if type in fixed_field_names:
                fields_to_delete = fixed_field_names[type]
            else:
                prefix = f"{type}_"
                fields_to_delete = [field for field in frame_group if field.startswith(prefix)]
            for field in fields_to_delete:
                if field in frame_group:
                    del frame_group[field]

def _clear_stale_analysis_frames(analysis_group, new_n_frames):
    """Keeps one emptied frameNNNNN subgroup per combined frame; drops the rest."""
    frame_names = sorted(
        name for name in analysis_group
        if name.startswith('frame') and isinstance(analysis_group[name], h5py.Group)
    )
    for name in frame_names:
        idx = int(name[len('frame'):])
        if idx >= new_n_frames:
            del analysis_group[name]
        else:
            frame_group = analysis_group[name]
            for field in list(frame_group.keys()):
                del frame_group[field]


def _check_combine_keys(average_all, sum_all, number_to_average, number_to_sum):
    """Validates combine_frames options, mirroring Conversion.check_keys."""
    if average_all and sum_all:
        raise ValueError("average_all and sum_all cannot be used at the same time")
    if (number_to_average is not None) and (number_to_sum is not None):
        raise ValueError("number_to_average and number_to_sum cannot be used at the same time")
    for num in (number_to_average, number_to_sum):
        if num is not None:
            if not (isinstance(num, int) and num > 0):
                raise ValueError("number_to_average/number_to_sum must be positive integer")
    number_to_combine = number_to_average or number_to_sum

    if number_to_combine:
        if average_all:
            raise ValueError("average_all and number_to_average/number_to_sum cannot be used at the same time")
        if sum_all:
            raise ValueError("sum_all and number_to_average/number_to_sum cannot be used at the same time")
    if not (average_all or sum_all or number_to_combine):
        raise ValueError("One of average_all, sum_all, number_to_average or number_to_sum must be specified")
    return number_to_combine


def _build_combine_blocks(n_frames, average_all, sum_all, number_to_combine):
    """Splits frame indices into blocks to be combined, mirroring Conversion.update_conversion."""
    if average_all or sum_all:
        return [list(range(n_frames))]

    blocks_full = n_frames // number_to_combine
    blocks = [list(range(i, i + number_to_combine))
             for i in range(0, blocks_full * number_to_combine, number_to_combine)]
    remaining = n_frames % number_to_combine
    if remaining > 0:
        warnings.warn(f"{remaining} frames left, combining them separately.")
        blocks.append(list(range(n_frames - remaining, n_frames)))
    return blocks


def _combine_dataset_blocks(group, name, blocks, op, resizable=False):
    """
    Reduces one dataset's leading (frame) axis block-wise, in place,
    streaming from disk instead of loading the whole dataset into memory.

    resizable=True recreates the dataset chunked/unlimited (like
    DataSaver.create_dataset) so later DataSaver calls can still append
    frames; used only for the main signal dataset.
    """
    dset = group[name]
    dtype = dset.dtype
    attrs = dict(dset.attrs)
    frame_shape = dset.shape[1:]
    is_numeric = np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.integer)

    tmp_name = f"{name}__combine_tmp"
    if tmp_name in group:
        del group[tmp_name]
    create_kwargs = {"shape": (len(blocks),) + frame_shape, "dtype": dtype}
    if resizable:
        create_kwargs["maxshape"] = (None,) + frame_shape
        create_kwargs["chunks"] = True
    else:
        create_kwargs["maxshape"] = None
    new_dset = group.create_dataset(tmp_name, **create_kwargs)

    for i, block in enumerate(blocks):
        reduced = _stream_reduce_block(dset, block[0], block[-1] + 1, op)
        if is_numeric:
            reduced = np.asarray(reduced).astype(dtype)
        new_dset[i] = reduced

    del group[name]
    group.move(tmp_name, name)
    group[name].attrs.update(attrs)


def _stream_reduce_block(dset, start, stop, op, chunk_size=64):
    """
    Reduces dset[start:stop] along axis 0, chunk_size frames at a time,
    NaN-aware like np.nanmean/np.nansum -- except a pixel that is NaN in
    every frame of the block stays NaN instead of becoming 0.
    """
    if op == 'first':
        return dset[start]

    acc_sum, acc_count = None, None
    for s in range(start, stop, chunk_size):
        e = min(s + chunk_size, stop)
        sub = np.asarray(dset[s:e])
        if np.issubdtype(sub.dtype, np.floating):
            nan_mask = np.isnan(sub)
            sub_sum = np.where(nan_mask, 0, sub).sum(axis=0)
            sub_count = (~nan_mask).sum(axis=0)
        else:
            sub_sum = sub.sum(axis=0)
            sub_count = sub.shape[0]
        acc_sum = sub_sum if acc_sum is None else acc_sum + sub_sum
        acc_count = sub_count if acc_count is None else acc_count + sub_count

    all_nan = acc_count == 0
    if op == 'sum':
        result = acc_sum
    elif op == 'mean':
        with np.errstate(invalid='ignore', divide='ignore'):
            result = acc_sum / acc_count
    else:
        raise ValueError(f"Unknown combine operation {op}")

    if np.any(all_nan):
        result = np.where(all_nan, np.nan, result)
    return result


def _repack_h5_file(path):
    """Rewrites the file into a fresh copy and swaps it in, since HDF5 doesn't
    reclaim space freed by deleting/recreating datasets in place."""
    tmp_path = f"{path}.repack.tmp"
    with h5py.File(path, "r") as src, h5py.File(tmp_path, "w") as dst:
        dst.attrs.update(src.attrs)
        for key in src:
            src.copy(key, dst, key)
    os.replace(tmp_path, path)


def _set_techniques_info_single_entry(h5grp, information_list, overwrite = False):
        for i, info_dict in enumerate(information_list):
            # if f"technique_{i}" in h5grp:
            #     continue
            h5subgrp = h5grp.create_group(f"technique_{i}")
            h5subgrp.attrs.update({'NX_class': 'NXnote', 'EX_required': 'true'})
            for key, value in info_dict.items():
                h5subgrp.create_dataset(key, data = value).attrs.update({'type': 'NX_CHAR'})

def _set_beamtime_information_single_entry(h5grp, information_dict):
    """Saves the beamtime information."""

    if 'notes' in h5grp:
        del h5grp['notes']
    # h5subgrp = h5grp.require_group('notes')
    h5subgrp = h5grp.create_group('notes')
    h5subgrp.attrs.update({'NX_class': 'NXnote', 'EX_required': 'true'})
    required_keys = ['description','proposal_id', 'principal_investigator', 'title', 'DOI', ]

    for name in information_dict:
        h5subgrp.create_dataset(name, data = information_dict[name]).attrs.update({'type': 'NX_CHAR'})
    for required_key in required_keys:
        if required_key not in h5subgrp.keys():
            h5subgrp.create_dataset(required_key, data = 'nan')

def _set_user_information_single_entry(h5grp, user_information):
    """Saves the user information."""

    h5subgrp = h5grp.require_group('users')
    h5subgrp.attrs.update({'NX_class': 'NXuser', 'EX_required': 'true'})

    field_name = user_information.pop('field_name', 'user_1')
    if field_name in h5subgrp:
        del h5subgrp[field_name]
    h5subgrp.create_group(field_name)
    h5subgrp[field_name].attrs.update({'NX_class': 'NXuser', 'EX_required': 'true'})
    for name in user_information:
        if name == 'field_name':
            continue
        h5subgrp[field_name].create_dataset(name, data = user_information[name]).attrs.update({'type': 'NX_CHAR'})

def read_group(h5grp):
    """Recursively read an HDF5 group into a dictionary."""
    data = {}
    for key, item in h5grp.items():
        if isinstance(item, h5py.Group):
            data[key] = read_group(item)
        else:  # h5py.Dataset
            value = item[()]
            if isinstance(value, np.generic):
                value = value.item()
            # Decode bytes
            if isinstance(value, bytes):
                value = value.decode("utf-8")

            data[key] = value
    return data

def read_single_group(h5grp, prohibited_keys = None):
    """Read an HDF5 group."""
    data = {}
    for key, item in h5grp.items():
        if isinstance(item, h5py.Group):
            continue
        else:  # h5py.Dataset
            value = item[()]
            if isinstance(value, np.generic):
                value = value.item()
            # Decode bytes
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            if prohibited_keys and key in prohibited_keys:
                continue
            data[key] = value
    return data



def load_analysis(root_entry, matrix, img_name, frame_num = None):
    img = get_img(root_entry, img_name, frame_num)
    analysis = Conversion(matrix, img_raw = None)
    setattr(analysis, img_name, img)
    analysis.ai_list = analysis.matrix[0].params.ai
    # analysis.converted_frame_num = root_entry['data/frame_num'][()]
    analysis.converted_frame_num = list(range(len(img)))
    analysis.filename = get_filename(root_entry, frame_num)
    return analysis

import numpy as np

def get_filename(root_entry, frame_num=None):
    """
    Retrieve filename(s) from HDF5 'data/filename'.

    Parameters
    ----------
    root_entry : h5py.Group
        The root HDF5 entry containing 'data/filename'.
    frame_num : int or list of int or np.ndarray, optional
        Frame index or list of indices to select filenames.

    Returns
    -------
    filename : str or list of str
        Filename(s) corresponding to the specified frame(s).
    """
    try:
        filenames_dataset = root_entry['data/filename'][()]
        # Convert bytes to string if needed
        if isinstance(filenames_dataset, bytes):
            filenames_dataset = filenames_dataset.decode('utf-8')
        # If it is a single string and no frame_num is specified
        if isinstance(filenames_dataset, str):
            return filenames_dataset
        # If it's an array of strings (e.g., np.ndarray of bytes)
        if frame_num is None:
            # return all filenames as a list of strings
            return [f.decode('utf-8') if isinstance(f, bytes) else f for f in filenames_dataset]
        if isinstance(frame_num, int):
            f = filenames_dataset[frame_num]
            return f.decode('utf-8') if isinstance(f, bytes) else f
        if isinstance(frame_num, (list, np.ndarray)):
            return [
                f.decode('utf-8') if isinstance(f, bytes) else f
                for i, f in enumerate(filenames_dataset) if i in frame_num
            ]
        # raise ValueError("Invalid type for frame_num. Must be int, list, or np.ndarray.")
    except:
        return None


def get_img(root_entry, img_name, frame_num):
    img = None
    if frame_num is None:
        img = root_entry[f'data/{img_name}'][()]
    elif isinstance(frame_num, int):
        img = [root_entry[f'data/{img_name}'][frame_num]]
    elif isinstance(frame_num, list) or isinstance(frame_num, np.ndarray):
        img = [root_entry[f'data/{img_name}'][num] for num in frame_num]
    else:
        raise ValueError("frame_num must be int or list")
    return img


def load_martix(root_entry, axes, frame_num):
    params = load_params(root_entry, frame_num)
    matrix = CoordMaps(params)
    if matrix.sub_matrices is None:
        matrix.sub_matrices = [matrix]
    for mat in matrix.sub_matrices:
        for ax in axes:
            ax_value= root_entry[f'data/{ax}'][()]
            setattr(mat, ax, ax_value)
            if ax.startswith("q"):
                mat.dq = ax_value[1]-ax_value[0]
            elif ax.startswith("ang"):
                mat.dang = ax_value[1]-ax_value[0]
    return matrix




def load_params(root_entry, frame_num):
    ai = get_ai(root_entry, frame_num)
    params = ExpParams(
        SDD=root_entry['instrument/detector/distance'][()],
        wavelength=root_entry['instrument/monochromator/wavelength'][()] * 1e10,
        rot1=root_entry['instrument/detector/aequatorial_angle'][()],
        rot2=-root_entry['instrument/detector/polar_angle'][()],
        rot3=root_entry['instrument/detector/rotation_angle'][()],
        centerX=root_entry['instrument/detector/beam_center_x'][()],
        centerY=root_entry['instrument/detector/beam_center_y'][()],
        px_size=root_entry['instrument/detector/x_pixel_size'][()],
        ai=ai,
        fliplr=get_h5_value(root_entry, 'process/fliplr', False),
        flipud=get_h5_value(root_entry, 'process/flipud', False),
        transp=get_h5_value(root_entry, 'process/transp', False),
    )

    params._calc_poni_from_center()

    return params


def get_ai(root_entry, frame_num):
    ai = None
    if frame_num is None:
        ai = root_entry['instrument/angle_of_incidence'][()]
        # if len(ai) == 1:
        #     return ai[0]
    elif isinstance(frame_num, int):
        ai = [root_entry['instrument/angle_of_incidence'][()][frame_num]]
    elif isinstance(frame_num, list) or isinstance(frame_num, np.ndarray):
        ai = [root_entry['instrument/angle_of_incidence'][num] for num in frame_num]
    else:
        raise ValueError("frame_num must be int or list")
    return ai



def get_entry_type(root, entry):
    if not entry in root:
        raise ValueError(f"entry {entry} was not found in file")

    entry_data = root[f"/{entry}/data"]
    img_type = entry_data.attrs.get("signal")
    axes = entry_data.attrs.get("axes")
    description = get_description(img_type)
    shape = root[f'{entry}/data/{img_type}'].shape

    if img_type is None or axes is None or description is None:
        raise ValueError(f"{entry} is not a valid entry")

    return img_type, axes, description, shape


def get_description(img_type):
    description_dict = {
        'img_gid_q': 'cylindrical coordinate conversion for GID geometry',
        'img_gid_pol': 'polar coordinate conversion for GID geometry',
        'img_gid_pseudopol': 'pseudopolar coordinate conversion for GID geometry',
        'img_q': 'Cartesian coordinate conversion for transmission geometry',
        'img_pol': 'polar coordinate conversion for transmission geometry',
        'img_pseudopol': 'pseudopolar coordinate conversion for transmission geometry',
        'rad_cut_gid': 'radial profile for GID geometry',
        'rad_cut': 'radial profile for transmission geometry',
        'azim_cut_gid': 'azimuthal profile for GID geometry',
        'azim_cut': 'azimuthal profile for transmission geometry',
        'horiz_cut_gid': 'horizontal profile for GID geometry',
        'vert_cut_gid': 'vertical profile for GID geometry',
    }
    return description_dict.get(img_type)


def get_h5_value(root, path, default=None):
    try:
        return root[path][()]
    except:
        return default


These files are the licences of other people's software that Splicewell uses.
None of them says how Splicewell itself is licensed.

texts/     full texts of the licences named below and in docs/THIRD_PARTY.md
notices/   copyright notices of the libraries inside the PyAV, sounddevice and Qt packages, which
           do not carry them themselves. They are the copyright files that Debian and Ubuntu keep for the
           same libraries. The version packed with the app can be a little newer.

packaging/collect_licenses.py adds the licence files of the Python packages next to these when the
app is built.

One gap: there is no notice here for libvmaf (BSD-2-Clause-Patent), because it was not at hand when
this folder was made. Its licence is at https://github.com/Netflix/vmaf/blob/master/LICENSE

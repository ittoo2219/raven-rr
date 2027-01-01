// OpenRRUnsafe (2027-01-01, RAVEN RR 0.1.1): the few lines of the HDRP integration that need pointers, in an assembly of their own, so the
// game's scripts need not allow unsafe code. Used by OpenRRIndirectPass.HdrpGlobals: HDRP keeps copies of a 3.8 KB constant block in the
// data of its recorded passes, and reflection alone would copy the whole block to change four values in it (garbage in every frame).
// at, from: byte offsets inside the object or struct, from UnsafeUtility.GetFieldOffset. offsets: of 4-byte values, from there.
using Unity.Collections.LowLevel.Unsafe;

public static unsafe class OpenRRUnsafe
{
    public static void Write(object target, int at, int[] offsets, int[] values)
    {
        var p = (byte*)UnsafeUtility.PinGCObjectAndGetAddress(target, out ulong handle) + at;
        try { for (int i = 0; i < offsets.Length; i++) *(int*)(p + offsets[i]) = values[i]; }
        finally { UnsafeUtility.ReleaseGCObject(handle); }
    }

    public static void Write<T>(ref T target, int[] offsets, int[] values) where T : struct
    {
        var p = (byte*)UnsafeUtility.AddressOf(ref target);
        for (int i = 0; i < offsets.Length; i++) *(int*)(p + offsets[i]) = values[i];
    }

    // a struct T that is a field of the struct source
    public static void Copy<S, T>(ref S source, int from, ref T target) where S : struct where T : struct
        => UnsafeUtility.MemCpy(UnsafeUtility.AddressOf(ref target), (byte*)UnsafeUtility.AddressOf(ref source) + from, UnsafeUtility.SizeOf<T>());

    // a struct T that is a field of the object source
    public static void Copy<T>(object source, int from, ref T target) where T : struct
    {
        var p = (byte*)UnsafeUtility.PinGCObjectAndGetAddress(source, out ulong handle) + from;
        try { UnsafeUtility.MemCpy(UnsafeUtility.AddressOf(ref target), p, UnsafeUtility.SizeOf<T>()); }
        finally { UnsafeUtility.ReleaseGCObject(handle); }
    }
}

mod ffi;

fn main() {
    ffi::kokkos_initialize();

    println!("Hello World!");

    {
        let v1 = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        println!("Views created.");

        let v2 = ffi::create_mirror_view_and_copy(ffi::HostSpace(), &v1);

        println!("Mirror view created and copied.");

        assert_eq!(v2[(0, 0)], 1.0);

        let d1 = v2.extent(0).unwrap();
        let d2 = v2.extent(1).unwrap();

        println!("Extents of v2 : {d1}, {d2}");
    }

    ffi::kokkos_finalize();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Once;

    static INIT: Once = Once::new();

    fn initialize() {
        INIT.call_once(|| {
            ffi::kokkos_initialize();
        });
    }

    #[test]
    fn test_view_data_host() {
        initialize();
        let v1 = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );

        let v2 = ffi::create_mirror(ffi::HostSpace(), &v1);
        let v3 = ffi::create_mirror_view(ffi::HostSpace(), &v1);

        // Creating a mirror_view always results in a new memory allocation, thus we should have :
        assert_ne!(v1.data(), v2.data());

        // Creating a mirror on the same memory space as the source view results in a view looking at the same data, thus we should have :
        assert_eq!(v1.data(), v3.data());
    }

    #[test]
    fn test_view_data_device() {
        initialize();
        let v1 = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );

        let v2 = ffi::create_mirror(ffi::DeviceSpace(), &v1);
        let v3 = ffi::create_mirror_view(ffi::DeviceSpace(), &v1);

        // Creating a mirror_view always results in a new memory allocation, thus we should have :
        assert_ne!(v1.data(), v2.data());

        // Creating a mirror on the same memory space as the source view results in a view looking at the same data, thus we should have :
        assert_eq!(v1.data(), v3.data());
    }
}

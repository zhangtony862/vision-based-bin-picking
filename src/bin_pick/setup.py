from setuptools import find_packages, setup

package_name = 'bin_pick'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='magtonius',
    maintainer_email='magtonius@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            "movement = bin_pick.movement:main",
            "collision = bin_pick.collision:main",
            "pick_master = bin_pick.pick_master:main",
            # "pixel_inspector = bin_pick.pixel_inspector:main",
            "point_inspector = bin_pick.point_inspector:main",
            "bin_transform_controller = bin_pick.bin_transform_controller:main",
        ],
    },
)
